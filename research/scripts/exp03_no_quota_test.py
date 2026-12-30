"""Exp-03: What happens if we remove the forced 291/1709 POS quota split completely?

Compares:
  - InterNeg baseline (291/1709 split) + dedup
  - Pure noun only (0 adj) & Pure adj only (0 noun)
  - Raw unified pool (mix all 64,705 adj+noun by raw margin_mean, no quota) +/- dedup
  - Z-score template-calibrated unified pool (remove template mean/std offset, then mix all 64,705) +/- dedup
  - Quantile-rank unified pool (convert each template's margin to [0,1] rank, then mix all 64,705) +/- dedup
"""
import csv
import os
import sys
import time

import numpy as np
import torch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
INTERNEG_DIR = os.path.join(PROJECT_ROOT, "InterNeg")
sys.path.insert(0, INTERNEG_DIR)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "research", "scripts"))

from offline_static_analysis import compute_wordset_stats, load_caches, OOD_DATASETS
from exp02_modular_ablation import evaluate_with_grouping
from selection_modules import greedy_dedup_select


def split_unified_indices(unified_idx, n_adj_total):
    a_idx = [i for i in unified_idx if i < n_adj_total]
    n_idx = [i - n_adj_total for i in unified_idx if i >= n_adj_total]
    return a_idx, n_idx


def to_percentile_rank(scores: torch.Tensor) -> torch.Tensor:
    order = scores.argsort(descending=False)
    ranks = torch.empty_like(scores, dtype=torch.float32)
    ranks[order] = torch.linspace(0.0, 1.0, steps=len(scores))
    return ranks


def main():
    t0 = time.time()
    out_dir = os.path.join(PROJECT_ROOT, "research", "outputs", "exp03_no_quota")
    os.makedirs(out_dir, exist_ok=True)

    text_data, img_data = load_caches()
    logit_scale = text_data["logit_scale"]
    id_text = text_data["id_text_features"].float()
    id_pos_logits = {
        name: logit_scale * (img_data[name]["features"].float() @ id_text.t())
        for name in ["imagenet"] + OOD_DATASETS
    }

    adj_s = text_data["adj_stats"]["margin_mean"].float()
    noun_s = text_data["noun_stats"]["margin_mean"].float()
    adj_f = text_data["adj_text_features"]
    noun_f = text_data["noun_text_features"]
    n_adj_total = len(adj_s)
    n_noun_total = len(noun_s)

    print(f"Raw margin_mean distribution:")
    print(f"  adj  (n={n_adj_total:5d}): mean={adj_s.mean():.4f}, std={adj_s.std():.4f}, max={adj_s.max():.4f}, p95={torch.quantile(adj_s, 0.95):.4f}")
    print(f"  noun (n={n_noun_total:5d}): mean={noun_s.mean():.4f}, std={noun_s.std():.4f}, max={noun_s.max():.4f}, p95={torch.quantile(noun_s, 0.95):.4f}")

    all_feats = torch.cat([adj_f, noun_f], dim=0)
    all_pool = torch.arange(n_adj_total + n_noun_total)
    adj_pool = torch.arange(n_adj_total)
    noun_pool = torch.arange(n_noun_total)

    raw_unified = torch.cat([adj_s, noun_s], dim=0)
    z_adj = (adj_s - adj_s.mean()) / (adj_s.std() + 1e-8)
    z_noun = (noun_s - noun_s.mean()) / (noun_s.std() + 1e-8)
    z_unified = torch.cat([z_adj, z_noun], dim=0)
    q_unified = torch.cat([to_percentile_rank(adj_s), to_percentile_rank(noun_s)], dim=0)

    k = 2000
    experiments = [
        # Reference baselines (with 291/1709 split)
        ("ref_orig_291_1709", greedy_dedup_select(adj_pool, adj_s, adj_f, 291, None), greedy_dedup_select(noun_pool, noun_s, noun_f, 1709, None)),
        ("ref_dedup75_291_1709", greedy_dedup_select(adj_pool, adj_s, adj_f, 291, 0.75), greedy_dedup_select(noun_pool, noun_s, noun_f, 1709, 0.75)),
        # Extremes: single POS only
        ("only_noun_2000", [], greedy_dedup_select(noun_pool, noun_s, noun_f, k, None)),
        ("only_noun_2000_d75", [], greedy_dedup_select(noun_pool, noun_s, noun_f, k, 0.75)),
        ("only_adj_2000", greedy_dedup_select(adj_pool, adj_s, adj_f, k, None), []),
        ("only_adj_2000_d75", greedy_dedup_select(adj_pool, adj_s, adj_f, k, 0.75), []),
        # 1. Raw unified (zero quota, raw margin_mean)
        ("raw_unified_nodedup", *split_unified_indices(greedy_dedup_select(all_pool, raw_unified, all_feats, k, None), n_adj_total)),
        ("raw_unified_d80", *split_unified_indices(greedy_dedup_select(all_pool, raw_unified, all_feats, k, 0.80), n_adj_total)),
        ("raw_unified_d75", *split_unified_indices(greedy_dedup_select(all_pool, raw_unified, all_feats, k, 0.75), n_adj_total)),
        ("raw_unified_d70", *split_unified_indices(greedy_dedup_select(all_pool, raw_unified, all_feats, k, 0.70), n_adj_total)),
        # 2. Z-score template-calibrated unified (zero quota!)
        ("zscore_unified_nodedup", *split_unified_indices(greedy_dedup_select(all_pool, z_unified, all_feats, k, None), n_adj_total)),
        ("zscore_unified_d80", *split_unified_indices(greedy_dedup_select(all_pool, z_unified, all_feats, k, 0.80), n_adj_total)),
        ("zscore_unified_d75", *split_unified_indices(greedy_dedup_select(all_pool, z_unified, all_feats, k, 0.75), n_adj_total)),
        ("zscore_unified_d70", *split_unified_indices(greedy_dedup_select(all_pool, z_unified, all_feats, k, 0.70), n_adj_total)),
        # 3. Percentile-rank unified (zero quota!)
        ("pct_unified_nodedup", *split_unified_indices(greedy_dedup_select(all_pool, q_unified, all_feats, k, None), n_adj_total)),
        ("pct_unified_d75", *split_unified_indices(greedy_dedup_select(all_pool, q_unified, all_feats, k, 0.75), n_adj_total)),
    ]

    rows = []
    print(f"\n{'Method':24s} | {'Adj':>4s} {'Noun':>4s} {'Plnt%':>5s} | {'Four AU/FP':>11s} | {'Near AU/FP':>11s} | {'Far  AU/FP':>11s} | {'PlcFP':>5s} {'TexFP':>5s} {'iNat':>5s} {'NINC':>5s}")
    print("-" * 116)
    for name, a_idx, n_idx in experiments:
        ws = compute_wordset_stats(a_idx, n_idx, text_data)
        pd, bn = evaluate_with_grouping(a_idx, n_idx, text_data, img_data, id_pos_logits, group_mode="random")
        fb, nb, fab = bn["Four-OOD"], bn["Near-OOD"], bn["Far-OOD"]
        print(
            f"{name:24s} | {len(a_idx):4d} {len(n_idx):4d} {ws['plant_ratio']:4.1f}% | "
            f"{fb['AUROC']:5.2f}/{fb['FPR@95']:5.2f} | "
            f"{nb['AUROC']:5.2f}/{nb['FPR@95']:5.2f} | "
            f"{fab['AUROC']:5.2f}/{fab['FPR@95']:5.2f} | "
            f"{pd['places']['FPR@95']:5.2f} {pd['textures']['FPR@95']:5.2f} {pd['inaturalist']['FPR@95']:5.2f} {pd['ninco']['FPR@95']:5.2f}"
        )
        rows.append({
            "method": name,
            "n_adj": len(a_idx),
            "n_noun": len(n_idx),
            "plant_ratio": ws["plant_ratio"],
            "intra_nn_cos": ws["intra_nn_cos_mean"],
            "Four_AUROC": fb["AUROC"], "Four_FPR95": fb["FPR@95"],
            "Near_AUROC": nb["AUROC"], "Near_FPR95": nb["FPR@95"],
            "Far_AUROC": fab["AUROC"], "Far_FPR95": fab["FPR@95"],
            "sun_AUROC": pd["sun"]["AUROC"], "sun_FPR95": pd["sun"]["FPR@95"],
            "places_AUROC": pd["places"]["AUROC"], "places_FPR95": pd["places"]["FPR@95"],
            "inaturalist_AUROC": pd["inaturalist"]["AUROC"], "inaturalist_FPR95": pd["inaturalist"]["FPR@95"],
            "textures_AUROC": pd["textures"]["AUROC"], "textures_FPR95": pd["textures"]["FPR@95"],
            "ninco_AUROC": pd["ninco"]["AUROC"], "ninco_FPR95": pd["ninco"]["FPR@95"],
            "ssb_hard_AUROC": pd["ssb_hard"]["AUROC"], "ssb_hard_FPR95": pd["ssb_hard"]["FPR@95"],
            "openimage_o_AUROC": pd["openimage_o"]["AUROC"], "openimage_o_FPR95": pd["openimage_o"]["FPR@95"],
        })

    with open(os.path.join(out_dir, "summary_metrics.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved to {out_dir} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
