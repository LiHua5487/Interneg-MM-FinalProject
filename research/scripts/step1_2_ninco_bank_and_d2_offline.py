"""Step 1.2: Collect/load NINCO original dynamic bank and test Module D2 offline signal purity.

If research/cache/ninco_orig_dynamic_bank.pt does not exist, executes 1 exact original
InterNeg NINCO pass using cached CLIP ViT-B/16 image features (~75s) and saves the full
accumulated dynamic bank (features, dist_scores, ground-truth is_ood origin, mmin, batch_idx).

Then evaluates offline (in <2s):
  1. AUROC of D(d), R_3(d), R_5(d), and D_tilde + beta * R_k for distinguishing True OOD vs ID.
  2. Top-2000 active bank True OOD purity (%), ID contamination (%), intra-bank NN-cos,
     and cluster concentration (fraction of top-2000 with NN-cos > 0.90) across k in {3, 5}
     and beta values.
"""
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
INTERNEG_DIR = os.path.join(PROJECT_ROOT, "InterNeg")
sys.path.insert(0, INTERNEG_DIR)

from openood.evaluators.metrics import compute_all_metrics
from openood.networks.clip import clip
from openood.networks.clip_fixed_ood_prompt import get_templates, load_clip_to_cpu
from openood.postprocessors.dynamic_bank_selection import (
    _minmax_norm,
    compute_knn_consensus,
    rank_dynamic_bank_with_consensus,
)
from openood.postprocessors.oneoodprompt_postprocessor import encode_with_pseudo_tokens


def compute_grouped_conf(pos_logit, neg_logit, group_num=1, random_permute=True):
    drop = neg_logit.size(1) % group_num
    if drop > 0:
        neg_logit = neg_logit[:, :-drop]
    if random_permute:
        gen = torch.Generator(device=neg_logit.device).manual_seed(0)
        idx = torch.randperm(neg_logit.shape[1], generator=gen, device=neg_logit.device)
        neg_logit = neg_logit[:, idx].reshape(pos_logit.shape[0], group_num, -1).contiguous()
    else:
        neg_logit = neg_logit.reshape(pos_logit.shape[0], group_num, -1).contiguous()
    lse_pos = torch.logsumexp(pos_logit, dim=1, keepdim=True)
    lse_neg = torch.logsumexp(neg_logit, dim=2)
    return torch.sigmoid(lse_pos - lse_neg).mean(dim=1)


def collect_ninco_orig_bank(cache_path: str, seed: int = 0, batch_size: int = 256):
    t0 = time.time()
    os.chdir(INTERNEG_DIR)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    cache_dir = os.path.join(PROJECT_ROOT, "research", "cache")
    text_data = torch.load(os.path.join(cache_dir, "text_candidates_vitb16.pt"), map_location="cpu")
    id_d = torch.load(os.path.join(cache_dir, "image_features_vitb16", "imagenet.pt"), map_location="cpu")
    ninco_d = torch.load(os.path.join(cache_dir, "image_features_vitb16", "ninco.pt"), map_location="cpu")

    model = load_clip_to_cpu("ViT-B/16").cuda().eval()
    for p in model.parameters():
        p.requires_grad_(False)

    logit_scale = float(text_data["logit_scale"])
    class_num = 1000
    id_text = text_data["id_text_features"].float()
    class_img = text_data["id_class_img"].float().cuda()
    can_cos_id = text_data["cos_sim_id"].float()

    a_idx = text_data["adj_stats"]["margin_mean"].topk(291).indices
    n_idx = text_data["noun_stats"]["margin_mean"].topk(1709).indices
    static_neg = torch.cat(
        [text_data["adj_text_features"][a_idx], text_data["noun_text_features"][n_idx]], dim=0
    ).float()
    base_text_features = torch.cat([id_text, static_neg], dim=0).cuda()
    templates = get_templates("full")
    word_embed_dim = model.token_embedding.weight.shape[1]

    all_feats = torch.cat([id_d["features"], ninco_d["features"]], dim=0)
    all_labels = torch.cat([id_d["labels"], -torch.ones(ninco_d["features"].size(0), dtype=torch.long)], dim=0)
    n_total = all_feats.size(0)
    perm_gen = torch.Generator().manual_seed(seed)
    stream_order = torch.randperm(n_total, generator=perm_gen)

    bank = torch.zeros((0, 512), dtype=torch.float16)
    bank_scores = torch.zeros(0, dtype=torch.float32)
    bank_is_ood = torch.zeros(0, dtype=torch.bool)
    bank_mmin = torch.zeros(0, dtype=torch.float32)
    bank_batch = torch.zeros(0, dtype=torch.int32)
    extra_text_features = None

    all_preds = np.zeros(n_total, dtype=np.int64)
    all_confs = np.zeros(n_total, dtype=np.float32)
    all_gt = np.zeros(n_total, dtype=np.int64)
    all_triggered = np.zeros(n_total, dtype=bool)

    criterion = nn.CosineEmbeddingLoss()
    criterion_target = torch.as_tensor([1], dtype=torch.float).cuda()
    n_batches = (n_total + batch_size - 1) // batch_size

    for b_idx in range(n_batches):
        s_i = b_idx * batch_size
        e_i = min(n_total, s_i + batch_size)
        idxs = stream_order[s_i:e_i]
        im_f = all_feats[idxs].float().cuda()
        gt_b = all_labels[idxs]
        is_ood_b = (gt_b == -1)

        with torch.no_grad():
            tf = extra_text_features.cuda() if extra_text_features is not None else base_text_features
            output_vanilla = logit_scale * (im_f @ tf.t())
            _, pred_in = torch.max(output_vanilla[:, :class_num], dim=1)
            conf_in = compute_grouped_conf(
                output_vanilla[:, :class_num], output_vanilla[:, class_num:], group_num=1, random_permute=True
            )

        activate_indicator = conf_in < 0.35
        all_triggered[s_i:e_i] = activate_indicator.cpu().numpy()
        if torch.any(activate_indicator):
            act_cpu = activate_indicator.cpu()
            batch_im_features = im_f[activate_indicator]
            batch_is_ood = is_ood_b[act_cpu]
            bs = len(batch_im_features)

            oti_pseudo_tokens = torch.empty((bs, word_embed_dim), device="cuda")
            nn.init.normal_(oti_pseudo_tokens, std=0.02)
            oti_pseudo_tokens = nn.Parameter(oti_pseudo_tokens)
            optimizer = torch.optim.AdamW([oti_pseudo_tokens], lr=2e-2, weight_decay=0.01)
            scaler = torch.amp.GradScaler("cuda")

            for _ in range(10):
                optimizer.zero_grad()
                template_indexes = random.choices(range(len(templates)), k=bs)
                template_oti_texts = [templates[i].format(" $ ") for i in template_indexes]
                tokenized = clip.tokenize(template_oti_texts, truncate=True).cuda()
                with torch.amp.autocast("cuda"):
                    oti_feats = encode_with_pseudo_tokens(model, tokenized, oti_pseudo_tokens)
                    oti_loss = criterion(oti_feats.cuda(), batch_im_features, criterion_target)
                scaler.scale(oti_loss).backward()
                scaler.step(optimizer)
                scaler.update()

            with torch.no_grad():
                oti_feats = encode_with_pseudo_tokens(model, tokenized, oti_pseudo_tokens)
                oti_feats = oti_feats / oti_feats.norm(dim=-1, keepdim=True)
                new_cos = (oti_feats.float() @ class_img.t()).detach().cpu()
                margins = can_cos_id.unsqueeze(0) - new_cos
                mask = torch.all(new_cos < can_cos_id.unsqueeze(0), dim=1)
                if mask.any():
                    sel_feats = oti_feats[mask].detach().cpu().half()
                    sel_margins = margins[mask]
                    tmp_score = sel_margins.mean(dim=1)
                    sel_mmin = sel_margins.min(dim=1).values
                    sel_is_ood = batch_is_ood[mask]
                    sel_b = torch.full((sel_feats.size(0),), b_idx, dtype=torch.int32)

                    bank = torch.cat([bank, sel_feats], dim=0)
                    bank_scores = torch.cat([bank_scores, tmp_score], dim=0)
                    bank_is_ood = torch.cat([bank_is_ood, sel_is_ood], dim=0)
                    bank_mmin = torch.cat([bank_mmin, sel_mmin], dim=0)
                    bank_batch = torch.cat([bank_batch, sel_b], dim=0)

                    sorted_scores, sorted_indices = torch.sort(bank_scores, descending=True)
                    bank = bank[sorted_indices]
                    bank_scores = sorted_scores
                    bank_is_ood = bank_is_ood[sorted_indices]
                    bank_mmin = bank_mmin[sorted_indices]
                    bank_batch = bank_batch[sorted_indices]

                    extra_text_features = torch.cat(
                        (base_text_features.detach().cpu(), bank[:2000].float()), dim=0
                    )
                    output = logit_scale * (im_f @ extra_text_features.cuda().t())
                    _, pred_in = torch.max(output[:, :class_num], dim=1)
                    conf_in = compute_grouped_conf(
                        output[:, :class_num], output[:, class_num:], group_num=1, random_permute=True
                    )

        all_preds[s_i:e_i] = pred_in.cpu().numpy()
        all_confs[s_i:e_i] = conf_in.cpu().numpy()
        all_gt[s_i:e_i] = gt_b.numpy()

    fpr95, auroc, aupr_in, aupr_out, acc = compute_all_metrics(all_confs, all_gt, all_preds)
    payload = {
        "bank_features": bank,
        "bank_dist_scores": bank_scores,
        "bank_is_ood": bank_is_ood,
        "bank_mmin": bank_mmin,
        "bank_batch": bank_batch,
        "metrics": {
            "AUROC": round(auroc * 100, 2),
            "FPR@95": round(fpr95 * 100, 2),
            "AUPR_IN": round(aupr_in * 100, 2),
            "AUPR_OUT": round(aupr_out * 100, 2),
            "ACC": round(acc * 100, 2),
            "time_s": round(time.time() - t0, 1),
        },
        "all_confs": all_confs,
        "all_gt": all_gt,
        "all_triggered": all_triggered,
    }
    torch.save(payload, cache_path)
    print(f"Collected NINCO orig bank (N={len(bank)}) in {time.time() - t0:.1f}s -> {cache_path}")
    print(f"  Baseline metrics: {payload['metrics']}")
    return payload


def analyze_d2_offline(payload: dict, out_dir: str):
    feats = payload["bank_features"].float()
    dist_scores = payload["bank_dist_scores"].float()
    is_ood = payload["bank_is_ood"].numpy().astype(np.int32)  # 1=True OOD, 0=Misclassified ID
    n_total = len(is_ood)
    n_ood = int(is_ood.sum())
    n_id = n_total - n_ood

    print(f"\n=== D2 Offline Signal Purity on Full NINCO Bank (N={n_total}: OOD={n_ood} [{100*n_ood/n_total:.1f}%], ID={n_id} [{100*n_id/n_total:.1f}%]) ===")

    d_norm = _minmax_norm(dist_scores)
    auroc_d = roc_auc_score(is_ood, dist_scores.numpy()) * 100
    print(f"  Pure D(d) (orig mean distance) AUROC(OOD vs ID) = {auroc_d:.2f}%")

    r_by_k = {}
    for k in [3, 5]:
        r_k = compute_knn_consensus(feats, k=k)
        r_by_k[k] = r_k
        auc_rk = roc_auc_score(is_ood, r_k.numpy()) * 100
        ood_mean = float(r_k[is_ood == 1].mean())
        id_mean = float(r_k[is_ood == 0].mean())
        print(
            f"  Pure R_{k}(d) AUROC(OOD vs ID) = {auc_rk:.2f}% | "
            f"OOD mean={ood_mean:.4f} vs ID mean={id_mean:.4f} (gap=+{ood_mean - id_mean:.4f})"
        )

    # Evaluate Top-2000 purity & diversity metrics for (k, beta)
    rows = []
    print("\n" + "=" * 112)
    print(
        f"{'Setting':26s} | {'Sig AUC':>7s} | {'Top2k OOD%':>10s} | {'Top2k ID%':>9s} | "
        f"{'NN-cos':>6s} | {'>0.90%':>6s} | {'D_mean':>6s} | {'R_k mean':>8s}"
    )
    print("-" * 112)

    configs = [("orig (beta=0)", 5, 0.0, True)]
    for k in [3, 5]:
        for beta in [0.25, 0.50, 0.75, 1.00, 1.50, 2.00]:
            configs.append((f"k={k}, beta={beta:.2f} (norm)", k, beta, True))

    for label, k, beta, norm_rk in configs:
        r_k = r_by_k[k]
        if beta == 0.0:
            rank_score = d_norm
            idx = torch.argsort(dist_scores, descending=True)
        else:
            r_term = _minmax_norm(r_k) if norm_rk else r_k
            rank_score = d_norm + beta * r_term
            idx = rank_dynamic_bank_with_consensus(feats, dist_scores, k=k, beta=beta, normalize_rk=norm_rk)

        sig_auc = roc_auc_score(is_ood, rank_score.numpy()) * 100
        top2k = idx[:2000]
        top_ood_pct = float(is_ood[top2k.numpy()].mean() * 100)
        top_id_pct = 100.0 - top_ood_pct

        # Intra-bank NN-cos & near-duplicate (>0.90) concentration inside Top-2000
        top_f = F.normalize(feats[top2k].cuda(), dim=-1)
        sim_m = top_f @ top_f.t()
        sim_m.fill_diagonal_(-2.0)
        nn_vals = sim_m.max(dim=1).values.cpu().numpy()
        nn_mean = float(nn_vals.mean())
        gt90_pct = float((nn_vals > 0.90).mean() * 100)
        d_mean = float(dist_scores[top2k].mean())
        rk_mean = float(r_k[top2k].mean())

        print(
            f"{label:26s} | {sig_auc:6.2f}% | {top_ood_pct:9.2f}% | {top_id_pct:8.2f}% | "
            f"{nn_mean:6.4f} | {gt90_pct:5.1f}% | {d_mean:6.4f} | {rk_mean:8.4f}"
        )
        rows.append({
            "setting": label,
            "k": k,
            "beta": beta,
            "signal_auroc_ood_vs_id": round(sig_auc, 2),
            "top2k_ood_purity_pct": round(top_ood_pct, 2),
            "top2k_id_contam_pct": round(top_id_pct, 2),
            "top2k_nn_cos": round(nn_mean, 4),
            "top2k_nn_gt090_pct": round(gt90_pct, 2),
            "top2k_dist_mean": round(d_mean, 4),
            "top2k_rk_mean": round(rk_mean, 4),
        })

    out_path = os.path.join(out_dir, "d2_offline_purity.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "bank_total": n_total,
                "bank_ood": n_ood,
                "bank_id": n_id,
                "pure_dist_auroc": round(auroc_d, 2),
                "pure_r3_auroc": round(roc_auc_score(is_ood, r_by_k[3].numpy()) * 100, 2),
                "pure_r5_auroc": round(roc_auc_score(is_ood, r_by_k[5].numpy()) * 100, 2),
                "sweep": rows,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"\nSaved D2 offline purity analysis -> {out_path}")


def main():
    out_dir = os.path.join(PROJECT_ROOT, "research", "outputs", "step1_probe")
    os.makedirs(out_dir, exist_ok=True)
    bank_cache = os.path.join(PROJECT_ROOT, "research", "cache", "ninco_orig_dynamic_bank.pt")
    if os.path.exists(bank_cache):
        print(f"Loading existing NINCO orig dynamic bank from {bank_cache}")
        payload = torch.load(bank_cache, map_location="cpu", weights_only=False)
    else:
        payload = collect_ninco_orig_bank(bank_cache)
    analyze_d2_offline(payload, out_dir)


if __name__ == "__main__":
    main()
