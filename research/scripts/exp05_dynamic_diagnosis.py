"""Exp-05: Deep intermediate diagnosis of InterNeg's dynamic text-inversion module on NINCO.

Uses cached CLIP ViT-B/16 image features (skipping JPEG decode & image encoder forward)
while executing the EXACT InterNeg 10-step AdamW OTI text inversion & scoring pipeline.

Records detailed intermediate diagnostics per run:
  - Trigger counts: how many ID vs OOD samples cross conf < thres
  - Admission counts: how many ID vs OOD inverted tokens pass all(cos < can_cos_id)
  - Active bank[:2000] composition at Q1..Q5: % of tokens originating from ID vs OOD!
  - Mean margin_min and margin_mean of ID-origin vs OOD-origin bank tokens
  - Intra-bank nearest-neighbor cosine redundancy
  - Final OpenOOD metrics (AUROC, FPR@95, AUPR_IN, AUPR_OUT) and runtime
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
from openood.postprocessors.oneoodprompt_postprocessor import encode_with_pseudo_tokens
from selection_modules import greedy_dedup_select


def compute_grouped_conf(pos_logit, neg_logit, group_num=1, random_permute=True):
    drop = neg_logit.size(1) % group_num
    if drop > 0:
        neg_logit = neg_logit[:, :-drop]
    if random_permute:
        # Preserve exact InterNeg SEED=0 permutation behavior without clobbering global numpy/python RNG
        gen = torch.Generator(device=neg_logit.device).manual_seed(0)
        idx = torch.randperm(neg_logit.shape[1], generator=gen, device=neg_logit.device)
        neg_logit = neg_logit[:, idx].reshape(pos_logit.shape[0], group_num, -1).contiguous()
    else:
        neg_logit = neg_logit.reshape(pos_logit.shape[0], group_num, -1).contiguous()
    lse_pos = torch.logsumexp(pos_logit, dim=1, keepdim=True)
    lse_neg = torch.logsumexp(neg_logit, dim=2)
    return torch.sigmoid(lse_pos - lse_neg).mean(dim=1)


def run_dynamic_experiment(
    name: str,
    model,
    text_data: dict,
    id_feats: torch.Tensor,
    id_labels: torch.Tensor,
    ood_feats: torch.Tensor,
    dedup_tau_static=None,
    trigger_mode: str = "dynamic",       # "dynamic" (original) | "static" (static-anchored) | "static_strict"
    trigger_thres: float = 0.35,
    bank_min_margin_floor=None,          # optional min_margin admission filter for dynamic tokens
    bank_rank_mode: str = "mean",        # "mean" (original) | "min" | "p05"
    bank_dedup_tau=None,                 # optional dedup on dynamic bank
    group_num: int = 1,
    extra_text_max_length: int = 2000,
    batch_size: int = 256,
    seed: int = 0,
):
    t0 = time.time()
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    logit_scale = float(text_data["logit_scale"])
    class_num = 1000
    id_text = text_data["id_text_features"].float()
    class_img = text_data["id_class_img"].float().cuda()
    can_cos_id = text_data["cos_sim_id"].float()

    # Select static 2000 words (291 adj + 1709 noun)
    adj_s = text_data["adj_stats"]["margin_mean"]
    noun_s = text_data["noun_stats"]["margin_mean"]
    adj_f = text_data["adj_text_features"]
    noun_f = text_data["noun_text_features"]
    a_idx = greedy_dedup_select(torch.arange(len(adj_s)), adj_s, adj_f, 291, dedup_tau_static)
    n_idx = greedy_dedup_select(torch.arange(len(noun_s)), noun_s, noun_f, 1709, dedup_tau_static)

    static_neg = torch.cat([adj_f[a_idx], noun_f[n_idx]], dim=0).float()  # [2000, 512]
    base_text_features = torch.cat([id_text, static_neg], dim=0).cuda()   # [3000, 512]
    templates = get_templates("full")
    word_embed_dim = model.token_embedding.weight.shape[1]

    # Combine & shuffle ID + OOD identically to OODEvaluatorClipTTA
    all_feats = torch.cat([id_feats, ood_feats], dim=0)
    all_labels = torch.cat([id_labels, -torch.ones(ood_feats.size(0), dtype=torch.long)], dim=0)
    n_total = all_feats.size(0)
    perm_gen = torch.Generator().manual_seed(seed)
    stream_order = torch.randperm(n_total, generator=perm_gen)

    # Dynamic bank state + ground-truth origin tracking (diagnostic ONLY, never used by algorithm!)
    bank = torch.zeros((0, 512), dtype=torch.float16)
    bank_scores = torch.zeros(0, dtype=torch.float32)
    bank_is_ood = torch.zeros(0, dtype=torch.bool)
    bank_mmin = torch.zeros(0, dtype=torch.float32)
    extra_text_features = None

    all_preds = np.zeros(n_total, dtype=np.int64)
    all_confs = np.zeros(n_total, dtype=np.float32)
    all_gt = np.zeros(n_total, dtype=np.int64)

    diag = {
        "trig_id": 0,
        "trig_ood": 0,
        "pass_id": 0,
        "pass_ood": 0,
        "q_snapshots": [],
    }
    n_batches = (n_total + batch_size - 1) // batch_size
    q_points = {int((q + 1) * n_batches / 5) - 1: f"Q{q+1}" for q in range(5)}

    criterion = nn.CosineEmbeddingLoss()
    criterion_target = torch.as_tensor([1], dtype=torch.float).cuda()

    for b_idx in range(n_batches):
        s_i = b_idx * batch_size
        e_i = min(n_total, s_i + batch_size)
        idxs = stream_order[s_i:e_i]
        im_f = all_feats[idxs].float().cuda()
        gt_b = all_labels[idxs]
        is_ood_b = (gt_b == -1)

        with torch.no_grad():
            if extra_text_features is not None:
                output_vanilla = logit_scale * (im_f @ extra_text_features.cuda().t())
            else:
                output_vanilla = logit_scale * (im_f @ base_text_features.t())

            _, pred_in = torch.max(output_vanilla[:, :class_num], dim=1)
            pos_logit = output_vanilla[:, :class_num]
            neg_logit = output_vanilla[:, class_num:]
            conf_in = compute_grouped_conf(pos_logit, neg_logit, group_num=group_num, random_permute=True)

            if trigger_mode == "dynamic":
                conf_trig = conf_in
            elif trigger_mode == "static":
                static_neg_logit = output_vanilla[:, class_num : class_num + 2000]
                conf_trig = compute_grouped_conf(pos_logit, static_neg_logit, group_num=group_num, random_permute=True)
            else:
                raise ValueError(f"Unknown trigger_mode: {trigger_mode}")

        activate_indicator = conf_trig < trigger_thres
        if torch.any(activate_indicator):
            act_cpu = activate_indicator.cpu()
            diag["trig_ood"] += int((act_cpu & is_ood_b).sum().item())
            diag["trig_id"] += int((act_cpu & (~is_ood_b)).sum().item())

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
                tokenized_template_oti_texts = clip.tokenize(template_oti_texts, truncate=True).cuda()
                with torch.amp.autocast("cuda"):
                    template_oti_features = encode_with_pseudo_tokens(
                        model, tokenized_template_oti_texts, oti_pseudo_tokens
                    )
                    oti_loss = criterion(template_oti_features.cuda(), batch_im_features, criterion_target)
                scaler.scale(oti_loss).backward()
                scaler.step(optimizer)
                scaler.update()

            with torch.no_grad():
                template_oti_features = encode_with_pseudo_tokens(
                    model, tokenized_template_oti_texts, oti_pseudo_tokens
                )
                template_oti_features = template_oti_features / template_oti_features.norm(dim=-1, keepdim=True)

                new_cos = (template_oti_features.float() @ class_img.t()).detach().cpu()
                margins = can_cos_id.unsqueeze(0) - new_cos
                mask = torch.all(new_cos < can_cos_id.unsqueeze(0), dim=1)
                if bank_min_margin_floor is not None:
                    mask = mask & (margins.min(dim=1).values >= bank_min_margin_floor)

                if mask.any():
                    sel_feats = template_oti_features[mask].detach().cpu().half()
                    sel_margins = margins[mask]
                    sel_mmin = sel_margins.min(dim=1).values
                    sel_is_ood = batch_is_ood[mask]

                    diag["pass_ood"] += int(sel_is_ood.sum().item())
                    diag["pass_id"] += int((~sel_is_ood).sum().item())

                    if bank_rank_mode == "mean":
                        tmp_score = sel_margins.mean(dim=1)
                    elif bank_rank_mode == "min":
                        tmp_score = sel_mmin
                    elif bank_rank_mode == "p05":
                        tmp_score = sel_margins.kthvalue(50, dim=1).values
                    else:
                        raise ValueError(f"Unknown bank_rank_mode: {bank_rank_mode}")

                    combined_features = torch.cat([bank, sel_feats], dim=0)
                    combined_scores = torch.cat([bank_scores, tmp_score], dim=0)
                    combined_is_ood = torch.cat([bank_is_ood, sel_is_ood], dim=0)
                    combined_mmin = torch.cat([bank_mmin, sel_mmin], dim=0)

                    sorted_scores, sorted_indices = torch.sort(combined_scores, descending=True)
                    sorted_features = combined_features[sorted_indices]
                    sorted_is_ood = combined_is_ood[sorted_indices]
                    sorted_mmin = combined_mmin[sorted_indices]

                    if bank_dedup_tau is not None and sorted_features.size(0) > 1:
                        sf_norm = F.normalize(sorted_features.float().cuda(), dim=-1)
                        kept_buf = torch.empty((extra_text_max_length, sf_norm.size(1)), device=sf_norm.device)
                        kept_idx = []
                        n_kept = 0
                        for idx_i in range(sf_norm.size(0)):
                            v = sf_norm[idx_i]
                            if n_kept == 0 or (kept_buf[:n_kept] @ v).max().item() <= bank_dedup_tau:
                                kept_buf[n_kept] = v
                                kept_idx.append(idx_i)
                                n_kept += 1
                                if n_kept >= extra_text_max_length:
                                    break
                        kt = torch.tensor(kept_idx, dtype=torch.long)
                        sorted_features = sorted_features[kt]
                        sorted_scores = sorted_scores[kt]
                        sorted_is_ood = sorted_is_ood[kt]
                        sorted_mmin = sorted_mmin[kt]

                    bank = sorted_features
                    bank_scores = sorted_scores
                    bank_is_ood = sorted_is_ood
                    bank_mmin = sorted_mmin
                    extra_text_features = torch.cat(
                        (base_text_features.detach().cpu(), bank[:extra_text_max_length].float()), dim=0
                    )

                    output = logit_scale * (im_f @ extra_text_features.cuda().t())
                    _, pred_in = torch.max(output[:, :class_num], dim=1)
                    conf_in = compute_grouped_conf(
                        output[:, :class_num], output[:, class_num:], group_num=group_num, random_permute=True
                    )

        all_preds[s_i:e_i] = pred_in.cpu().numpy()
        all_confs[s_i:e_i] = conf_in.cpu().numpy()
        all_gt[s_i:e_i] = gt_b.numpy()

        if b_idx in q_points:
            active_n = min(len(bank), extra_text_max_length)
            act_ood = bank_is_ood[:active_n]
            id_pct = float((~act_ood).float().mean().item() * 100) if active_n > 0 else 0.0
            diag["q_snapshots"].append({
                "stage": q_points[b_idx],
                "bank_total": int(len(bank)),
                "bank_active": int(active_n),
                "active_id_contamination_pct": round(id_pct, 2),
            })

    # Final bank stats
    active_n = min(len(bank), extra_text_max_length)
    act_feats = F.normalize(bank[:active_n].float(), dim=-1)
    act_is_ood = bank_is_ood[:active_n]
    act_scores = bank_scores[:active_n]
    act_mmin = bank_mmin[:active_n]

    if active_n > 1:
        sim_m = (act_feats @ act_feats.t()).numpy()
        np.fill_diagonal(sim_m, -1.0)
        bank_nn_cos = float(sim_m.max(axis=1).mean())
    else:
        bank_nn_cos = 0.0

    id_contam_pct = float((~act_is_ood).float().mean().item() * 100) if active_n > 0 else 0.0
    ood_tok_mmean = float(act_scores[act_is_ood].mean().item()) if act_is_ood.any() else 0.0
    id_tok_mmean = float(act_scores[~act_is_ood].mean().item()) if (~act_is_ood).any() else 0.0
    ood_tok_mmin = float(act_mmin[act_is_ood].mean().item()) if act_is_ood.any() else 0.0
    id_tok_mmin = float(act_mmin[~act_is_ood].mean().item()) if (~act_is_ood).any() else 0.0

    fpr95, auroc, aupr_in, aupr_out, acc = compute_all_metrics(all_confs, all_gt, all_preds)
    dt = time.time() - t0

    # Q1..Q5 score timeline
    q_scores = []
    for q in range(5):
        s_q, e_q = q * n_total // 5, (q + 1) * n_total // 5
        cq, lq = all_confs[s_q:e_q], all_gt[s_q:e_q]
        ci, co = cq[lq >= 0], cq[lq == -1]
        q_scores.append({
            "stage": f"Q{q+1}",
            "id_mean": round(float(ci.mean()), 3),
            "id_lt035": round(float((ci < 0.35).mean() * 100), 1),
            "ood_mean": round(float(co.mean()), 3),
            "ood_lt035": round(float((co < 0.35).mean() * 100), 1),
        })

    result = {
        "name": name,
        "AUROC": round(auroc * 100, 2),
        "FPR@95": round(fpr95 * 100, 2),
        "AUPR_IN": round(aupr_in * 100, 2),
        "AUPR_OUT": round(aupr_out * 100, 2),
        "ACC": round(acc * 100, 2),
        "time_s": round(dt, 1),
        "trig_id": diag["trig_id"],
        "trig_ood": diag["trig_ood"],
        "trig_id_share_pct": round(100.0 * diag["trig_id"] / max(1, diag["trig_id"] + diag["trig_ood"]), 1),
        "pass_id": diag["pass_id"],
        "pass_ood": diag["pass_ood"],
        "bank_active_size": int(active_n),
        "bank_active_id_contamination_pct": round(id_contam_pct, 2),
        "bank_nn_cos": round(bank_nn_cos, 4),
        "ood_tok_margin_mean": round(ood_tok_mmean, 4),
        "id_tok_margin_mean": round(id_tok_mmean, 4),
        "ood_tok_margin_min": round(ood_tok_mmin, 4),
        "id_tok_margin_min": round(id_tok_mmin, 4),
        "q_snapshots": diag["q_snapshots"],
        "q_scores": q_scores,
    }
    print(f"\n[{name}] AUROC={result['AUROC']:.2f}% | FPR95={result['FPR@95']:.2f}% | AUPR_OUT={result['AUPR_OUT']:.2f}% | time={dt:.1f}s")
    print(f"  Triggered: ID={diag['trig_id']} / OOD={diag['trig_ood']} (ID share={result['trig_id_share_pct']}%) | Passed filter: ID={diag['pass_id']} / OOD={diag['pass_ood']}")
    print(f"  Active bank[:{active_n}]: ID contamination={id_contam_pct:.2f}% | intra NN-cos={bank_nn_cos:.4f}")
    print(f"  Token margins: OOD(mean={ood_tok_mmean:.4f}, min={ood_tok_mmin:.4f}) vs ID(mean={id_tok_mmean:.4f}, min={id_tok_mmin:.4f})")
    print("  Bank Q1-Q5 ID%:", " | ".join(f"{x['stage']}:{x['active_id_contamination_pct']:.1f}%(n={x['bank_active']})" for x in diag["q_snapshots"]))
    print("  Score Q1-Q5   :", " | ".join(f"{x['stage']}:id={x['id_mean']}/ood={x['ood_mean']}" for x in q_scores))
    return result


def main():
    os.chdir(INTERNEG_DIR)
    cache_dir = os.path.join(PROJECT_ROOT, "research", "cache")
    text_data = torch.load(os.path.join(cache_dir, "text_candidates_vitb16.pt"), map_location="cpu")
    id_d = torch.load(os.path.join(cache_dir, "image_features_vitb16", "imagenet.pt"), map_location="cpu")
    ninco_d = torch.load(os.path.join(cache_dir, "image_features_vitb16", "ninco.pt"), map_location="cpu")

    print("Loading CLIP ViT-B/16 (text encoder used for exact 10-step OTI)...")
    model = load_clip_to_cpu("ViT-B/16").cuda().eval()
    for p in model.parameters():
        p.requires_grad_(False)

    out_dir = os.path.join(PROJECT_ROOT, "research", "outputs", "exp05_dynamic_diagnosis")
    os.makedirs(out_dir, exist_ok=True)

    results = []
    # 1. Exact original baseline diagnosis
    results.append(run_dynamic_experiment(
        "D0_orig_dynamic",
        model, text_data, id_d["features"], id_d["labels"], ninco_d["features"],
        dedup_tau_static=None, trigger_mode="dynamic",
    ))
    # 2. D1: Static-anchored trigger (only change: trigger uses fixed static 2000 neg conf < 0.35)
    results.append(run_dynamic_experiment(
        "D1_orig_static_trig",
        model, text_data, id_d["features"], id_d["labels"], ninco_d["features"],
        dedup_tau_static=None, trigger_mode="static",
    ))
    # 3. Static dedup + original dynamic (our Exp-04 winner)
    results.append(run_dynamic_experiment(
        "D2_sdedup75_orig_dyn",
        model, text_data, id_d["features"], id_d["labels"], ninco_d["features"],
        dedup_tau_static=0.75, trigger_mode="dynamic",
    ))
    # 4. Static dedup + D1 static-anchored trigger
    results.append(run_dynamic_experiment(
        "D3_sdedup75_static_trig",
        model, text_data, id_d["features"], id_d["labels"], ninco_d["features"],
        dedup_tau_static=0.75, trigger_mode="static",
    ))
    # 5. Static dedup + D1 static-anchored trigger + dynamic bank dedup (tau=0.85)
    results.append(run_dynamic_experiment(
        "D4_sdedup75_static_trig_bd85",
        model, text_data, id_d["features"], id_d["labels"], ninco_d["features"],
        dedup_tau_static=0.75, trigger_mode="static", bank_dedup_tau=0.85,
    ))

    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved full dynamic diagnosis to {out_dir}")


if __name__ == "__main__":
    main()
