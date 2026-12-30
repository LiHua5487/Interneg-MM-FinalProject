"""Offline static-stage baseline, diagnostics, and selection strategy evaluation.

Strictly uses cached CLIP ViT-B/16 features in research/cache/.
Does NOT touch InterNeg source code or use any OOD information during word selection.

Outputs under research/outputs/offline_diagnostics/:
  - summary_metrics.csv      (per-method, per-dataset & benchmark averages)
  - wordset_stats.csv        (plant ratio, WordNet entropy, redundancy, ID-distance stats)
  - full_results.json        (full structured results)
  - selected_words/<name>.txt
"""
import csv
import json
import math
import os
import sys
import time
from collections import Counter

import numpy as np
import torch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
INTERNEG_DIR = os.path.join(PROJECT_ROOT, "InterNeg")
sys.path.insert(0, INTERNEG_DIR)

from openood.evaluators.metrics import compute_all_metrics


OOD_DATASETS = [
    "sun",
    "places",
    "inaturalist",
    "textures",
    "ninco",
    "ssb_hard",
    "openimage_o",
]

BENCHMARKS = {
    "Four-OOD": (["sun", "places", "inaturalist", "textures"], 5),
    "Near-OOD": (["ninco", "ssb_hard"], 1),
    "Far-OOD": (["openimage_o", "textures", "inaturalist"], 5),
}


def load_caches():
    cache_dir = os.path.join(PROJECT_ROOT, "research", "cache")
    text_data = torch.load(os.path.join(cache_dir, "text_candidates_vitb16.pt"), map_location="cpu")
    img_dir = os.path.join(cache_dir, "image_features_vitb16")
    img_data = {}
    for name in ["imagenet"] + OOD_DATASETS:
        img_data[name] = torch.load(os.path.join(img_dir, f"{name}.pt"), map_location="cpu")
    return text_data, img_data


def compute_wordset_stats(adj_idx, noun_idx, text_data):
    adj_feats = text_data["adj_text_features"][adj_idx].float()
    noun_feats = text_data["noun_text_features"][noun_idx].float()
    all_feats = torch.cat([adj_feats, noun_feats], dim=0)

    # WordNet category distribution for nouns
    noun_cats = [text_data["noun_categories"][i] for i in noun_idx]
    cat_counts = Counter(noun_cats)
    n_nouns = len(noun_idx)
    plant_count = cat_counts.get("noun.plant", 0)
    plant_ratio = plant_count / max(1, n_nouns)
    probs = np.array(list(cat_counts.values()), dtype=np.float64) / max(1, n_nouns)
    entropy = float(-(probs * np.log(probs + 1e-12)).sum())
    n_cats = len(cat_counts)

    # Pairwise cosine redundancy among selected 2000 words (2000x2000 is tiny!)
    sim_mat = (all_feats @ all_feats.t()).numpy()
    np.fill_diagonal(sim_mat, -1.0)
    nn_sim_mean = float(sim_mat.max(axis=1).mean())
    nn_sim_p90 = float(np.percentile(sim_mat.max(axis=1), 90))
    # Mean off-diagonal cosine
    n = sim_mat.shape[0]
    off_diag_mean = float((sim_mat.sum() + n) / (n * (n - 1)))

    # Distance/margin stats wrt ID
    n_st = text_data["noun_stats"]
    a_st = text_data["adj_stats"]
    margin_mean = float(torch.cat([a_st["margin_mean"][adj_idx], n_st["margin_mean"][noun_idx]]).mean())
    margin_min = float(torch.cat([a_st["margin_min"][adj_idx], n_st["margin_min"][noun_idx]]).mean())
    sim_mean = float(torch.cat([a_st["sim_mean"][adj_idx], n_st["sim_mean"][noun_idx]]).mean())
    sim_max = float(torch.cat([a_st["sim_max"][adj_idx], n_st["sim_max"][noun_idx]]).mean())

    return {
        "n_adj": len(adj_idx),
        "n_noun": len(noun_idx),
        "plant_count": plant_count,
        "plant_ratio": round(plant_ratio * 100, 2),
        "noun_cat_count": n_cats,
        "noun_cat_entropy": round(entropy, 4),
        "top3_noun_cats": "; ".join(f"{k}:{v}" for k, v in cat_counts.most_common(3)),
        "intra_cos_mean": round(off_diag_mean, 4),
        "intra_nn_cos_mean": round(nn_sim_mean, 4),
        "intra_nn_cos_p90": round(nn_sim_p90, 4),
        "id_sim_mean": round(sim_mean, 4),
        "id_sim_max_mean": round(sim_max, 4),
        "margin_mean_avg": round(margin_mean, 4),
        "margin_min_avg": round(margin_min, 4),
    }


@torch.no_grad()
def evaluate_static_wordset(
    adj_idx,
    noun_idx,
    text_data,
    img_data,
    id_pos_logits_cache,
    device="cuda",
    group_nums=(5, 1),
):
    """Exact InterNeg static scoring on all 7 OOD datasets (zero TTA)."""
    logit_scale = text_data["logit_scale"]
    neg_feats = torch.cat(
        [
            text_data["adj_text_features"][adj_idx],
            text_data["noun_text_features"][noun_idx],
        ],
        dim=0,
    ).float().to(device)  # [2000, 512]
    n_neg = neg_feats.size(0)

    # Precompute permutation indices matching OneOodPromptDevelopPostprocessor (SEED=0)
    perm_by_g = {}
    for g in group_nums:
        drop = n_neg % g
        eff = n_neg - drop
        torch.manual_seed(0)
        torch.cuda.manual_seed(0)
        idx = torch.randperm(eff, device=device)
        perm_by_g[g] = (eff, idx)

    def score_dataset(name):
        feats = img_data[name]["features"].float()
        pos_logits = id_pos_logits_cache[name]  # [N, 1000] on CPU float32
        n_samples = feats.size(0)
        bs = 2048
        confs_by_g = {g: [] for g in group_nums}
        preds_list = []
        max_neg_sim_list = []
        top10_neg_sim_list = []
        max_id_sim_list = []

        for s in range(0, n_samples, bs):
            f_b = feats[s : s + bs].to(device)
            p_b = pos_logits[s : s + bs].to(device)
            neg_cos = f_b @ neg_feats.t()  # [B, 2000]
            neg_l = logit_scale * neg_cos

            preds_list.append(p_b.argmax(dim=1).cpu())
            max_id_sim_list.append((p_b.max(dim=1).values / logit_scale).cpu())
            max_neg_sim_list.append(neg_cos.max(dim=1).values.cpu())
            top10_neg_sim_list.append(neg_cos.topk(10, dim=1).values.mean(dim=1).cpu())

            for g in group_nums:
                eff, perm_idx = perm_by_g[g]
                nl = neg_l[:, :eff][:, perm_idx].reshape(f_b.size(0), g, -1)
                # Vectorized exact match to InterNeg grouped softmax sum
                # For each group: sum_c exp(pos_c) / (sum_c exp(pos_c) + sum_k exp(neg_{g,k}))
                # Compute with numerical stability via logsumexp
                lse_pos = torch.logsumexp(p_b, dim=1, keepdim=True)  # [B, 1]
                lse_neg = torch.logsumexp(nl, dim=2)                  # [B, G]
                # pos_score_g = sigmoid(lse_pos - lse_neg)
                pos_score = torch.sigmoid(lse_pos - lse_neg).mean(dim=1)
                confs_by_g[g].append(pos_score.cpu())

        return {
            "preds": torch.cat(preds_list).numpy(),
            "confs": {g: torch.cat(confs_by_g[g]).numpy() for g in group_nums},
            "max_id_sim": float(torch.cat(max_id_sim_list).mean()),
            "max_neg_sim": float(torch.cat(max_neg_sim_list).mean()),
            "top10_neg_sim": float(torch.cat(top10_neg_sim_list).mean()),
        }

    id_out = score_dataset("imagenet")
    id_labels = img_data["imagenet"]["labels"].numpy()

    per_ds = {}
    for ds_name in OOD_DATASETS:
        g = 1 if ds_name in ("ninco", "ssb_hard") else 5
        ood_out = score_dataset(ds_name)
        id_conf = id_out["confs"][g]
        ood_conf = ood_out["confs"][g]

        conf = np.concatenate([id_conf, ood_conf])
        pred = np.concatenate([id_out["preds"], ood_out["preds"]])
        label = np.concatenate([id_labels, -np.ones(len(ood_conf), dtype=np.int64)])
        fpr95, auroc, aupr_in, aupr_out, acc = compute_all_metrics(conf, label, pred)

        per_ds[ds_name] = {
            "group_num": g,
            "FPR@95": round(fpr95 * 100, 2),
            "AUROC": round(auroc * 100, 2),
            "AUPR_IN": round(aupr_in * 100, 2),
            "AUPR_OUT": round(aupr_out * 100, 2),
            "ACC": round(acc * 100, 2),
            "id_conf_mean": round(float(id_conf.mean()), 4),
            "ood_conf_mean": round(float(ood_conf.mean()), 4),
            "id_below_035": round(float((id_conf < 0.35).mean() * 100), 2),
            "ood_below_035": round(float((ood_conf < 0.35).mean() * 100), 2),
            "id_max_neg_sim": round(id_out["max_neg_sim"], 4),
            "ood_max_neg_sim": round(ood_out["max_neg_sim"], 4),
            "ood_top10_neg_sim": round(ood_out["top10_neg_sim"], 4),
        }

    bench_summary = {}
    for b_name, (ds_list, _) in BENCHMARKS.items():
        bench_summary[b_name] = {
            "FPR@95": round(float(np.mean([per_ds[d]["FPR@95"] for d in ds_list])), 2),
            "AUROC": round(float(np.mean([per_ds[d]["AUROC"] for d in ds_list])), 2),
            "ood_below_035": round(float(np.mean([per_ds[d]["ood_below_035"] for d in ds_list])), 2),
            "id_below_035": round(float(np.mean([per_ds[d]["id_below_035"] for d in ds_list])), 2),
        }

    return per_ds, bench_summary


# ---------------- Selection Strategies (100% ID + WordNet only!) ----------------

def select_topk(scores: torch.Tensor, k: int):
    return scores.topk(k).indices.tolist()


@torch.no_grad()
def select_greedy_dedup(scores: torch.Tensor, feats: torch.Tensor, k: int, tau_dup: float, device="cuda"):
    """Iterate candidates in descending score order; skip if max cos sim to selected > tau_dup."""
    order = scores.argsort(descending=True).tolist()
    f_gpu = feats.float().to(device)
    selected = []
    sel_vecs = torch.empty((k, f_gpu.size(1)), device=device, dtype=torch.float32)

    # First pass with strict threshold
    for idx in order:
        v = f_gpu[idx]
        if len(selected) == 0:
            sel_vecs[0] = v
            selected.append(idx)
        else:
            max_sim = (sel_vecs[: len(selected)] @ v).max().item()
            if max_sim <= tau_dup:
                sel_vecs[len(selected)] = v
                selected.append(idx)
                if len(selected) == k:
                    break

    # Fallback if threshold is too strict to reach k: fill remaining by smallest max_sim
    if len(selected) < k:
        selected_set = set(selected)
        rem = [i for i in order if i not in selected_set]
        # Compute max sim to selected in chunks
        rem_t = torch.tensor(rem, dtype=torch.long)
        max_sims = []
        for s in range(0, len(rem_t), 4096):
            chunk = f_gpu[rem_t[s : s + 4096]]
            ms = (chunk @ sel_vecs[: len(selected)].t()).max(dim=1).values
            max_sims.append(ms.cpu())
        max_sims = torch.cat(max_sims)
        fill_order = max_sims.argsort().tolist()
        for pos in fill_order[: k - len(selected)]:
            selected.append(rem[pos])
    return selected


@torch.no_grad()
def select_mmr(scores: torch.Tensor, feats: torch.Tensor, k: int, lam: float, pool_size: int = 20000, device="cuda"):
    """Maximal Marginal Relevance: (1-lam)*norm_score - lam*max_sim_to_selected."""
    n = scores.size(0)
    m = min(pool_size, n)
    pool_idx = scores.topk(m).indices
    pool_scores = scores[pool_idx].float().to(device)
    # Z-score / min-max normalize scores to [0, 1]
    s_min, s_max = pool_scores.min(), pool_scores.max()
    norm_s = (pool_scores - s_min) / (s_max - s_min + 1e-8)

    pool_feats = feats[pool_idx].float().to(device)
    max_sim = torch.full((m,), -1.0, device=device)
    chosen_mask = torch.zeros(m, dtype=torch.bool, device=device)
    selected_local = []

    # First pick: highest score
    first = int(norm_s.argmax().item())
    selected_local.append(first)
    chosen_mask[first] = True
    sims = pool_feats @ pool_feats[first]
    max_sim = torch.maximum(max_sim, sims)

    for _ in range(1, k):
        mmr = (1.0 - lam) * norm_s - lam * max_sim
        mmr[chosen_mask] = -1e9
        nxt = int(mmr.argmax().item())
        selected_local.append(nxt)
        chosen_mask[nxt] = True
        sims = pool_feats @ pool_feats[nxt]
        max_sim = torch.maximum(max_sim, sims)

    return pool_idx[selected_local].tolist()


def select_distance_bucket(scores: torch.Tensor, k: int, low_q: float, high_q: float, seed: int = 0):
    """Select k words uniformly at random from a score quantile slice [low_q, high_q].
    Note: scores = margin_mean, so low_q=0 is CLOSEST to ID, high_q=1 is FARTHEST from ID.
    """
    order = scores.argsort(descending=False)  # ascending: closest to ID -> farthest
    n = len(order)
    lo = int(n * low_q)
    hi = int(n * high_q)
    bucket = order[lo:hi].tolist()
    rng = np.random.default_rng(seed)
    if len(bucket) <= k:
        return bucket
    pick = rng.choice(bucket, size=k, replace=False)
    return pick.tolist()


def select_bucket_dedup(scores: torch.Tensor, feats: torch.Tensor, k: int, low_q: float, high_q: float, tau_dup: float, sort_desc: bool = True):
    """Select k deduplicated words from a score quantile slice [low_q, high_q]."""
    order = scores.argsort(descending=False)  # closest -> farthest
    n = len(order)
    lo = int(n * low_q)
    hi = int(n * high_q)
    sub_idx = order[lo:hi]
    sub_scores = scores[sub_idx] if sort_desc else -scores[sub_idx]
    sub_feats = feats[sub_idx]
    local_sel = select_greedy_dedup(sub_scores, sub_feats, k=k, tau_dup=tau_dup)
    return sub_idx[local_sel].tolist()


@torch.no_grad()
def compute_id_density_debiased_margin(text_data, gamma: float = 10.0, device="cuda"):
    """Downweight dense clusters in ImageNet-1K visual prototypes (e.g. 120 dog breeds) so
    rare ID semantic groups (e.g. 29 plant classes) get balanced influence on margin ranking."""
    class_img = text_data["id_class_img"].float().to(device)  # [1000, 512]
    sim_id = class_img @ class_img.t()
    density = torch.exp(gamma * sim_id).sum(dim=1)
    weights = (1.0 / density)
    weights = (weights / weights.sum()).cpu()  # [1000]

    # Need per-class similarities: recompute fast from cached text feats & class_img
    can_cos_id = text_data["cos_sim_id"].float()
    id_const = (weights * can_cos_id).sum()
    weighted_v = (weights.unsqueeze(1) * text_data["id_class_img"].float()).sum(dim=0)  # [512]

    adj_score = id_const - (text_data["adj_text_features"].float() @ weighted_v)
    noun_score = id_const - (text_data["noun_text_features"].float() @ weighted_v)
    return adj_score, noun_score, weights


def main():
    t0 = time.time()
    out_dir = os.path.join(PROJECT_ROOT, "research", "outputs", "offline_diagnostics")
    words_dir = os.path.join(out_dir, "selected_words")
    os.makedirs(words_dir, exist_ok=True)

    print("Loading cached text and image features...")
    text_data, img_data = load_caches()
    logit_scale = text_data["logit_scale"]
    id_text = text_data["id_text_features"].float()  # [1000, 512]

    # Precompute pos_logits [N, 1000] once per dataset on CPU (fast & saves GPU work)
    print("Precomputing ID class logits for all 8 datasets...")
    id_pos_logits = {}
    for name in ["imagenet"] + OOD_DATASETS:
        f = img_data[name]["features"].float()
        id_pos_logits[name] = logit_scale * (f @ id_text.t())

    # Verify ID accuracy
    id_acc = (id_pos_logits["imagenet"].argmax(dim=1) == img_data["imagenet"]["labels"]).float().mean().item() * 100
    print(f"[CHECK] ImageNet Val Top-1 ACC = {id_acc:.2f}% (InterNeg reference: 66.80%)")

    n_adj_k = 291
    n_noun_k = 1709
    adj_mm = text_data["adj_stats"]["margin_mean"]
    noun_mm = text_data["noun_stats"]["margin_mean"]
    adj_feats = text_data["adj_text_features"]
    noun_feats = text_data["noun_text_features"]

    # Build diagnostic & candidate strategies
    strategies = []

    # 1. Baselines
    strategies.append(("01_orig_mean", select_topk(adj_mm, n_adj_k), select_topk(noun_mm, n_noun_k)))
    strategies.append((
        "02_neglabel_t2t_p95",
        select_topk(-text_data["adj_stats"]["neglabel_t2t_p95"], n_adj_k),
        select_topk(-text_data["noun_stats"]["neglabel_t2t_p95"], n_noun_k),
    ))
    strategies.append((
        "03_random_safe",
        select_distance_bucket(adj_mm, n_adj_k, 0.0, 1.0, seed=0),
        select_distance_bucket(noun_mm, n_noun_k, 0.0, 1.0, seed=0),
    ))

    # 2. Distance buckets (5 quintiles: B1=closest 20% to ID ... B5=farthest 20% from ID)
    for b_i in range(5):
        lo, hi = b_i * 0.2, (b_i + 1) * 0.2
        strategies.append((
            f"10_bucket_Q{b_i+1}_{int(lo*100)}_{int(hi*100)}",
            select_distance_bucket(adj_mm, n_adj_k, lo, hi, seed=0),
            select_distance_bucket(noun_mm, n_noun_k, lo, hi, seed=0),
        ))

    # 3. Distance extremes: closest top-2000 (still safe!) vs middle-high vs farthest
    strategies.append((
        "11_closest_safe_top2000",
        select_topk(-adj_mm, n_adj_k),
        select_topk(-noun_mm, n_noun_k),
    ))
    strategies.append((
        "12_safe_high_visual_simmax",
        select_topk(text_data["adj_stats"]["sim_max"], n_adj_k),
        select_topk(text_data["noun_stats"]["sim_max"], n_noun_k),
    ))

    # 4. Diversity via Greedy Cosine Deduplication (starting from original mean order)
    for tau in [0.85, 0.80, 0.75, 0.70]:
        strategies.append((
            f"20_dedup_mean_tau{int(tau*100)}",
            select_greedy_dedup(adj_mm, adj_feats, n_adj_k, tau_dup=tau),
            select_greedy_dedup(noun_mm, noun_feats, n_noun_k, tau_dup=tau),
        ))

    # 5. Diversity via MMR (pool=20000)
    for lam in [0.3, 0.5, 0.7]:
        strategies.append((
            f"21_mmr_mean_lam{int(lam*10)}",
            select_mmr(adj_mm, adj_feats, n_adj_k, lam=lam, pool_size=9420),
            select_mmr(noun_mm, noun_feats, n_noun_k, lam=lam, pool_size=20000),
        ))

    # 6. ID-Prototype Density Debiasing (alone & + dedup)
    adj_deb, noun_deb, _ = compute_id_density_debiased_margin(text_data, gamma=10.0)
    strategies.append((
        "30_id_debiased_g10",
        select_topk(adj_deb, n_adj_k),
        select_topk(noun_deb, n_noun_k),
    ))
    for tau in [0.80, 0.75]:
        strategies.append((
            f"31_id_debiased_g10_dedup{int(tau*100)}",
            select_greedy_dedup(adj_deb, adj_feats, n_adj_k, tau_dup=tau),
            select_greedy_dedup(noun_deb, noun_feats, n_noun_k, tau_dup=tau),
        ))

    # 7. Moderate-distance / Dual-ring + Dedup (testing user's "not too close, not too far, diverse")
    # 7a. Middle-far band [40%, 90%] with dedup
    strategies.append((
        "40_band_40_90_dedup75",
        select_bucket_dedup(adj_mm, adj_feats, n_adj_k, 0.4, 0.9, tau_dup=0.75, sort_desc=True),
        select_bucket_dedup(noun_mm, noun_feats, n_noun_k, 0.4, 0.9, tau_dup=0.75, sort_desc=True),
    ))
    # 7b. Dual-ring: half from outer [70%,100%] + half from middle [20%,70%], both deduplicated
    for name_tag, outer_frac, tau in [("41_dualring_50_50_d75", 0.5, 0.75), ("42_dualring_70_30_d75", 0.7, 0.75)]:
        na_out = int(n_adj_k * outer_frac)
        na_mid = n_adj_k - na_out
        nn_out = int(n_noun_k * outer_frac)
        nn_mid = n_noun_k - nn_out
        a_sel = select_bucket_dedup(adj_mm, adj_feats, na_out, 0.7, 1.0, tau_dup=tau, sort_desc=True) + \
                select_bucket_dedup(adj_mm, adj_feats, na_mid, 0.2, 0.7, tau_dup=tau, sort_desc=True)
        n_sel = select_bucket_dedup(noun_mm, noun_feats, nn_out, 0.7, 1.0, tau_dup=tau, sort_desc=True) + \
                select_bucket_dedup(noun_mm, noun_feats, nn_mid, 0.2, 0.7, tau_dup=tau, sort_desc=True)
        strategies.append((name_tag, a_sel, n_sel))

    # Evaluate all strategies
    all_results = {}
    summary_rows = []
    wordset_rows = []

    print(f"\nEvaluating {len(strategies)} static strategies across all 7 OOD datasets...")
    header = (
        f"{'Method':28s} | {'Plant%':>6s} {'NNcos':>5s} | "
        f"{'Four AU/FP':>12s} | {'Near AU/FP':>12s} | {'Far  AU/FP':>12s} | "
        f"{'Tex FP':>6s} {'Plc FP':>6s} {'iNatFP':>6s} | {'Tex<35':>6s} {'ID<35':>5s}"
    )
    print(header)
    print("-" * len(header))

    for name, a_idx, n_idx in strategies:
        wstats = compute_wordset_stats(a_idx, n_idx, text_data)
        per_ds, bench = evaluate_static_wordset(a_idx, n_idx, text_data, img_data, id_pos_logits)

        all_results[name] = {
            "wordset_stats": wstats,
            "benchmarks": bench,
            "per_dataset": per_ds,
        }

        # Save selected word list
        with open(os.path.join(words_dir, f"{name}.txt"), "w", encoding="utf-8") as wf:
            for i in a_idx:
                wf.write(f"adj\t{text_data['adj_words'][i]}\t{text_data['adj_categories'][i]}\n")
            for i in n_idx:
                wf.write(f"noun\t{text_data['noun_words'][i]}\t{text_data['noun_categories'][i]}\n")

        f_b, n_b, fa_b = bench["Four-OOD"], bench["Near-OOD"], bench["Far-OOD"]
        print(
            f"{name:28s} | {wstats['plant_ratio']:5.1f}% {wstats['intra_nn_cos_mean']:.3f} | "
            f"{f_b['AUROC']:5.2f}/{f_b['FPR@95']:5.2f} | "
            f"{n_b['AUROC']:5.2f}/{n_b['FPR@95']:5.2f} | "
            f"{fa_b['AUROC']:5.2f}/{fa_b['FPR@95']:5.2f} | "
            f"{per_ds['textures']['FPR@95']:6.2f} {per_ds['places']['FPR@95']:6.2f} {per_ds['inaturalist']['FPR@95']:6.2f} | "
            f"{per_ds['textures']['ood_below_035']:5.1f}% {per_ds['textures']['id_below_035']:4.1f}%"
        )

        row = {
            "method": name,
            "Four_AUROC": f_b["AUROC"],
            "Four_FPR95": f_b["FPR@95"],
            "Near_AUROC": n_b["AUROC"],
            "Near_FPR95": n_b["FPR@95"],
            "Far_AUROC": fa_b["AUROC"],
            "Far_FPR95": fa_b["FPR@95"],
        }
        for ds in OOD_DATASETS:
            row[f"{ds}_AUROC"] = per_ds[ds]["AUROC"]
            row[f"{ds}_FPR95"] = per_ds[ds]["FPR@95"]
            row[f"{ds}_ood_lt035"] = per_ds[ds]["ood_below_035"]
            row[f"{ds}_id_lt035"] = per_ds[ds]["id_below_035"]
            row[f"{ds}_ood_max_neg"] = per_ds[ds]["ood_max_neg_sim"]
        summary_rows.append(row)

        wrow = {"method": name}
        wrow.update(wstats)
        wordset_rows.append(wrow)

    # Save CSVs and JSON
    with open(os.path.join(out_dir, "summary_metrics.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    with open(os.path.join(out_dir, "wordset_stats.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(wordset_rows[0].keys()))
        writer.writeheader()
        writer.writerows(wordset_rows)

    with open(os.path.join(out_dir, "full_results.json"), "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print(f"\nSaved all offline diagnostic results to {out_dir} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
