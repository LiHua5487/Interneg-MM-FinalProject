"""Step 1.3: Fast modular online probe on NINCO (cached image features + exact 10-step OTI).

Tests Modules S (hard75 or MMR), D1 (causal / mask_self), and D2 (small-k consensus)
individually and in combination, recording overall metrics, Q1..Q5 trajectories,
bank OOD purity, and triggered ID/OOD score tail distributions.
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
INTERNEG_DIR = os.path.join(PROJECT_ROOT, "InterNeg")
sys.path.insert(0, INTERNEG_DIR)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "research", "scripts"))

from openood.evaluators.metrics import compute_all_metrics
from openood.networks.clip import clip
from openood.networks.clip_fixed_ood_prompt import get_templates, load_clip_to_cpu
from openood.networks.negative_text_selection import select_mmr_from_features
from openood.postprocessors.dynamic_bank_selection import rank_dynamic_bank_with_consensus
from openood.postprocessors.oneoodprompt_postprocessor import encode_with_pseudo_tokens
from selection_modules import greedy_dedup_select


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


def summarize_tails(confs: np.ndarray, gt: np.ndarray, triggered: np.ndarray):
    is_id = gt >= 0
    is_ood = gt == -1

    def _stats(arr):
        if len(arr) == 0:
            return {"n": 0}
        return {
            "n": int(len(arr)),
            "mean": round(float(arr.mean()), 4),
            "p05": round(float(np.percentile(arr, 5)), 4),
            "p50": round(float(np.percentile(arr, 50)), 4),
            "p95": round(float(np.percentile(arr, 95)), 4),
            "lt035_pct": round(float((arr < 0.35).mean() * 100), 2),
        }

    return {
        "all_id": _stats(confs[is_id]),
        "all_ood": _stats(confs[is_ood]),
        "trig_id": _stats(confs[is_id & triggered]),
        "trig_ood": _stats(confs[is_ood & triggered]),
    }


def select_static_neg(text_data, static_mode: str):
    adj_s = text_data["adj_stats"]["margin_mean"]
    noun_s = text_data["noun_stats"]["margin_mean"]
    adj_f = text_data["adj_text_features"]
    noun_f = text_data["noun_text_features"]

    if static_mode == "orig":
        a_idx = adj_s.topk(291).indices.tolist()
        n_idx = noun_s.topk(1709).indices.tolist()
    elif static_mode == "hard75":
        a_idx = greedy_dedup_select(torch.arange(len(adj_s)), adj_s, adj_f, 291, 0.75)
        n_idx = greedy_dedup_select(torch.arange(len(noun_s)), noun_s, noun_f, 1709, 0.75)
    elif static_mode.startswith("mmr_"):
        alpha = float(static_mode.split("_")[1])
        a_idx = select_mmr_from_features(adj_s, adj_f, 291, alpha=alpha)
        n_idx = select_mmr_from_features(noun_s, noun_f, 1709, alpha=alpha)
    else:
        raise ValueError(f"Unknown static_mode: {static_mode}")

    return torch.cat([adj_f[a_idx], noun_f[n_idx]], dim=0).float()


def run_probe(args):
    t0 = time.time()
    os.chdir(INTERNEG_DIR)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    cache_dir = os.path.join(PROJECT_ROOT, "research", "cache")
    text_data = torch.load(os.path.join(cache_dir, "text_candidates_vitb16.pt"), map_location="cpu", weights_only=False)
    id_d = torch.load(os.path.join(cache_dir, "image_features_vitb16", "imagenet.pt"), map_location="cpu", weights_only=False)
    ninco_d = torch.load(os.path.join(cache_dir, "image_features_vitb16", "ninco.pt"), map_location="cpu", weights_only=False)

    model = load_clip_to_cpu("ViT-B/16").cuda().eval()
    for p in model.parameters():
        p.requires_grad_(False)

    logit_scale = float(text_data["logit_scale"])
    class_num = 1000
    id_text = text_data["id_text_features"].float()
    class_img = text_data["id_class_img"].float().cuda()
    can_cos_id = text_data["cos_sim_id"].float()

    static_neg = select_static_neg(text_data, args.static_mode)
    base_text_features = torch.cat([id_text, static_neg], dim=0).cuda()
    templates = get_templates("full")
    word_embed_dim = model.token_embedding.weight.shape[1]

    all_feats = torch.cat([id_d["features"], ninco_d["features"]], dim=0)
    all_labels = torch.cat([id_d["labels"], -torch.ones(ninco_d["features"].size(0), dtype=torch.long)], dim=0)
    n_total = all_feats.size(0)
    perm_gen = torch.Generator().manual_seed(args.seed)
    stream_order = torch.randperm(n_total, generator=perm_gen)

    bank = torch.zeros((0, 512), dtype=torch.float16)
    bank_scores = torch.zeros(0, dtype=torch.float32)
    bank_is_ood = torch.zeros(0, dtype=torch.bool)
    extra_text_features = None
    extra_max_len = 2000

    all_preds = np.zeros(n_total, dtype=np.int64)
    all_confs = np.zeros(n_total, dtype=np.float32)
    all_gt = np.zeros(n_total, dtype=np.int64)
    all_triggered = np.zeros(n_total, dtype=bool)
    trig_id_cnt, trig_ood_cnt, pass_id_cnt, pass_ood_cnt = 0, 0, 0, 0

    criterion = nn.CosineEmbeddingLoss()
    criterion_target = torch.as_tensor([1], dtype=torch.float).cuda()
    batch_size = 256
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
        act_cpu = activate_indicator.cpu()
        all_triggered[s_i:e_i] = act_cpu.numpy()

        if torch.any(activate_indicator):
            trig_ood_cnt += int((act_cpu & is_ood_b).sum().item())
            trig_id_cnt += int((act_cpu & (~is_ood_b)).sum().item())

            batch_im_features = im_f[activate_indicator]
            batch_is_ood = is_ood_b[act_cpu]
            bs = len(batch_im_features)

            oti_pseudo_tokens = torch.empty((bs, word_embed_dim), device="cuda")
            nn.init.normal_(oti_pseudo_tokens, std=0.02)
            oti_pseudo_tokens = nn.Parameter(oti_pseudo_tokens)
            optimizer = torch.optim.AdamW([oti_pseudo_tokens], lr=2e-2, weight_decay=0.01)
            scaler = torch.amp.GradScaler("cuda")

            oti_chunk = 48
            for _ in range(10):
                optimizer.zero_grad()
                template_indexes = random.choices(range(len(templates)), k=bs)
                template_oti_texts = [templates[i].format(" $ ") for i in template_indexes]
                tokenized = clip.tokenize(template_oti_texts, truncate=True).cuda()
                for c_s in range(0, bs, oti_chunk):
                    c_e = min(bs, c_s + oti_chunk)
                    with torch.amp.autocast("cuda"):
                        oti_feats_c = encode_with_pseudo_tokens(
                            model, tokenized[c_s:c_e], oti_pseudo_tokens[c_s:c_e]
                        )
                        oti_loss_c = (1.0 - F.cosine_similarity(oti_feats_c.cuda(), batch_im_features[c_s:c_e])).sum() / bs
                    scaler.scale(oti_loss_c).backward()
                scaler.step(optimizer)
                scaler.update()

            with torch.no_grad():
                oti_chunks = []
                for c_s in range(0, bs, oti_chunk):
                    c_e = min(bs, c_s + oti_chunk)
                    oti_chunks.append(
                        encode_with_pseudo_tokens(model, tokenized[c_s:c_e], oti_pseudo_tokens[c_s:c_e])
                    )
                oti_feats = torch.cat(oti_chunks, dim=0)
                oti_feats = oti_feats / oti_feats.norm(dim=-1, keepdim=True)
                new_cos = (oti_feats.float() @ class_img.t()).detach().cpu()
                margins = can_cos_id.unsqueeze(0) - new_cos
                mask = torch.all(new_cos < can_cos_id.unsqueeze(0), dim=1)

                if mask.any():
                    sel_feats = oti_feats[mask].detach().cpu().half()
                    tmp_score = margins[mask].mean(dim=1)
                    sel_is_ood = batch_is_ood[mask]
                    pass_ood_cnt += int(sel_is_ood.sum().item())
                    pass_id_cnt += int((~sel_is_ood).sum().item())

                    prev_len = bank.size(0)
                    combined_features = torch.cat([bank, sel_feats], dim=0)
                    combined_scores = torch.cat([bank_scores, tmp_score], dim=0)
                    combined_is_ood = torch.cat([bank_is_ood, sel_is_ood], dim=0)

                    use_d2 = (
                        args.d2_k > 0
                        and args.d2_beta != 0.0
                        and combined_features.size(0) > extra_max_len
                    )
                    if use_d2:
                        sorted_indices = rank_dynamic_bank_with_consensus(
                            combined_features,
                            combined_scores,
                            k=args.d2_k,
                            beta=args.d2_beta,
                        )
                        sorted_scores = combined_scores[sorted_indices]
                        sorted_features = combined_features[sorted_indices]
                        sorted_is_ood = combined_is_ood[sorted_indices]
                    else:
                        sorted_scores, sorted_indices = torch.sort(combined_scores, descending=True)
                        sorted_features = combined_features[sorted_indices]
                        sorted_is_ood = combined_is_ood[sorted_indices]

                    bank = sorted_features
                    bank_scores = sorted_scores
                    bank_is_ood = sorted_is_ood
                    extra_text_features = torch.cat(
                        (base_text_features.detach().cpu(), bank[:extra_max_len].float()), dim=0
                    )

                    if args.d1_mode != "causal":
                        output = logit_scale * (im_f @ extra_text_features.cuda().t())
                        _, pred_in = torch.max(output[:, :class_num], dim=1)
                        pos_logit = output[:, :class_num]
                        neg_logit = output[:, class_num:]

                        if args.d1_mode == "mask_self":
                            act_batch_idx = torch.nonzero(activate_indicator, as_tuple=False).squeeze(1).cpu()
                            passing_batch_idx = act_batch_idx[mask]
                            combined_origin = torch.cat([
                                torch.full((prev_len,), -1, dtype=torch.long),
                                passing_batch_idx,
                            ])
                            active_origin = combined_origin[sorted_indices[:extra_max_len]]
                            static_neg_num = base_text_features.size(0) - class_num
                            self_slots = torch.nonzero(active_origin >= 0, as_tuple=False).squeeze(1)
                            if self_slots.numel() > 0:
                                neg_logit = neg_logit.clone()
                                neg_logit[
                                    active_origin[self_slots].to(neg_logit.device),
                                    static_neg_num + self_slots.to(neg_logit.device),
                                ] = float("-inf")

                        conf_in = compute_grouped_conf(pos_logit, neg_logit, group_num=1, random_permute=True)

        all_preds[s_i:e_i] = pred_in.cpu().numpy()
        all_confs[s_i:e_i] = conf_in.cpu().numpy()
        all_gt[s_i:e_i] = gt_b.numpy()
        if (b_idx + 1) % 40 == 0 or (b_idx + 1) == n_batches:
            print(f"  [{args.name}] batch {b_idx+1}/{n_batches} | elapsed={time.time()-t0:.1f}s | bank={len(bank)}", flush=True)

    fpr95, auroc, aupr_in, aupr_out, acc = compute_all_metrics(all_confs, all_gt, all_preds)
    active_n = min(len(bank), extra_max_len)
    act_is_ood = bank_is_ood[:active_n]
    top2k_ood_pct = float(act_is_ood.float().mean().item() * 100) if active_n > 0 else 0.0
    act_f = F.normalize(bank[:active_n].float().cuda(), dim=-1)
    sim_m = act_f @ act_f.t()
    sim_m.fill_diagonal_(-2.0)
    nn_cos = float(sim_m.max(dim=1).values.mean().item()) if active_n > 1 else 0.0

    tails = summarize_tails(all_confs, all_gt, all_triggered)
    q_scores = []
    for q in range(5):
        s_q, e_q = q * n_total // 5, (q + 1) * n_total // 5
        cq, lq = all_confs[s_q:e_q], all_gt[s_q:e_q]
        ci, co = cq[lq >= 0], cq[lq == -1]
        q_scores.append({
            "stage": f"Q{q+1}",
            "id_mean": round(float(ci.mean()), 3),
            "ood_mean": round(float(co.mean()), 3),
            "ood_lt035": round(float((co < 0.35).mean() * 100), 1),
        })

    result = {
        "name": args.name,
        "config": {
            "static_mode": args.static_mode,
            "d1_mode": args.d1_mode,
            "d2_k": args.d2_k,
            "d2_beta": args.d2_beta,
            "seed": args.seed,
        },
        "AUROC": round(auroc * 100, 2),
        "FPR@95": round(fpr95 * 100, 2),
        "AUPR_IN": round(aupr_in * 100, 2),
        "AUPR_OUT": round(aupr_out * 100, 2),
        "ACC": round(acc * 100, 2),
        "time_s": round(time.time() - t0, 1),
        "trig_id": trig_id_cnt,
        "trig_ood": trig_ood_cnt,
        "pass_id": pass_id_cnt,
        "pass_ood": pass_ood_cnt,
        "bank_total": int(len(bank)),
        "top2k_ood_purity_pct": round(top2k_ood_pct, 2),
        "top2k_nn_cos": round(nn_cos, 4),
        "tails": tails,
        "q_scores": q_scores,
    }

    out_dir = os.path.join(PROJECT_ROOT, "research", "outputs", "step1_probe")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"online_{args.name}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"\n[{args.name}] AUROC={result['AUROC']:.2f}% | FPR95={result['FPR@95']:.2f}% | AUPR_OUT={result['AUPR_OUT']:.2f}% | time={result['time_s']}s")
    print(f"  Bank: total={result['bank_total']}, Top2k OOD={result['top2k_ood_purity_pct']:.2f}%, NN-cos={result['top2k_nn_cos']:.4f}")
    print(f"  Triggered: ID={trig_id_cnt}, OOD={trig_ood_cnt} | Passed: ID={pass_id_cnt}, OOD={pass_ood_cnt}")
    print(f"  Tails all_id : {tails['all_id']}")
    print(f"  Tails all_ood: {tails['all_ood']}")
    print(f"  Tails trig_id : {tails['trig_id']}")
    print(f"  Tails trig_ood: {tails['trig_ood']}")
    print("  Q1-Q5:", " | ".join(f"{x['stage']}:id={x['id_mean']}/ood={x['ood_mean']}(<35:{x['ood_lt035']}%)" for x in q_scores))


def print_cached_orig_tails():
    bank_cache = os.path.join(PROJECT_ROOT, "research", "cache", "ninco_orig_dynamic_bank.pt")
    p = torch.load(bank_cache, map_location="cpu", weights_only=False)
    tails = summarize_tails(p["all_confs"], p["all_gt"], p["all_triggered"])
    print("\n[Cached D0_orig reference]")
    print(f"  Metrics: {p['metrics']}")
    print(f"  Tails all_id  : {tails['all_id']}")
    print(f"  Tails all_ood : {tails['all_ood']}")
    print(f"  Tails trig_id : {tails['trig_id']}")
    print(f"  Tails trig_ood: {tails['trig_ood']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", type=str, required=True)
    parser.add_argument("--static-mode", type=str, default="orig")
    parser.add_argument("--d1-mode", type=str, default="orig", choices=["orig", "causal", "mask_self"])
    parser.add_argument("--d2-k", type=int, default=0)
    parser.add_argument("--d2-beta", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--print-orig-tails", action="store_true")
    args = parser.parse_args()
    if args.print_orig_tails:
        print_cached_orig_tails()
    run_probe(args)


if __name__ == "__main__":
    main()
