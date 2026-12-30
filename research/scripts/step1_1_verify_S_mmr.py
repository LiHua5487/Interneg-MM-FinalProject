"""Step 1.1: Fast offline verification of Module S (MMR soft dedup) vs orig & hard dedup(tau=0.75).

Uses cached CLIP ViT-B/16 features in research/cache/ and calls the exact production
implementation `select_mmr_from_features` in InterNeg/openood/networks/negative_text_selection.py.
"""
import csv
import json
import os
import sys
import time

import torch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
INTERNEG_DIR = os.path.join(PROJECT_ROOT, "InterNeg")
sys.path.insert(0, INTERNEG_DIR)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "research", "scripts"))

from openood.networks.negative_text_selection import select_mmr_from_features
from offline_static_analysis import (
    OOD_DATASETS,
    compute_wordset_stats,
    evaluate_static_wordset,
    load_caches,
    select_greedy_dedup,
    select_topk,
)


def main():
    t0 = time.time()
    out_dir = os.path.join(PROJECT_ROOT, "research", "outputs", "step1_probe")
    os.makedirs(out_dir, exist_ok=True)

    text_data, img_data = load_caches()
    logit_scale = text_data["logit_scale"]
    id_text = text_data["id_text_features"].float()

    id_pos_logits = {}
    for name in ["imagenet"] + OOD_DATASETS:
        f = img_data[name]["features"].float()
        id_pos_logits[name] = logit_scale * (f @ id_text.t())

    n_adj_k = 291
    n_noun_k = 1709
    adj_mm = text_data["adj_stats"]["margin_mean"]
    noun_mm = text_data["noun_stats"]["margin_mean"]
    adj_feats = text_data["adj_text_features"]
    noun_feats = text_data["noun_text_features"]

    strategies = [
        ("orig", select_topk(adj_mm, n_adj_k), select_topk(noun_mm, n_noun_k)),
        (
            "hard_dedup_0.75",
            select_greedy_dedup(adj_mm, adj_feats, n_adj_k, tau_dup=0.75),
            select_greedy_dedup(noun_mm, noun_feats, n_noun_k, tau_dup=0.75),
        ),
    ]
    for alpha in [0.20, 0.35, 0.50]:
        t_sel = time.time()
        a_idx = select_mmr_from_features(adj_mm, adj_feats, n_adj_k, alpha=alpha)
        n_idx = select_mmr_from_features(noun_mm, noun_feats, n_noun_k, alpha=alpha)
        print(f"MMR(alpha={alpha:.2f}) selection time: {time.time() - t_sel:.2f}s")
        strategies.append((f"S_mmr_{alpha:.2f}", a_idx, n_idx))

    all_results = {}
    rows = []
    print("\n" + "=" * 128)
    print(
        f"{'Method':18s} | {'Plant%':>6s} {'NNcos':>5s} | "
        f"{'Near AU/FP':>12s} | {'NINCO AU/FP':>12s} | {'Far  AU/FP':>12s} | "
        f"{'Four AU/FP':>12s} | {'Plc FP':>6s} {'Tex FP':>6s} {'OImgFP':>6s}"
    )
    print("-" * 128)

    for name, a_idx, n_idx in strategies:
        wstats = compute_wordset_stats(a_idx, n_idx, text_data)
        per_ds, bench = evaluate_static_wordset(a_idx, n_idx, text_data, img_data, id_pos_logits)
        all_results[name] = {
            "wordset_stats": wstats,
            "benchmarks": bench,
            "per_dataset": per_ds,
        }
        nb, fb, fourb = bench["Near-OOD"], bench["Far-OOD"], bench["Four-OOD"]
        nin = per_ds["ninco"]
        print(
            f"{name:18s} | {wstats['plant_ratio']:5.1f}% {wstats['intra_nn_cos_mean']:.3f} | "
            f"{nb['AUROC']:5.2f}/{nb['FPR@95']:5.2f} | "
            f"{nin['AUROC']:5.2f}/{nin['FPR@95']:5.2f} | "
            f"{fb['AUROC']:5.2f}/{fb['FPR@95']:5.2f} | "
            f"{fourb['AUROC']:5.2f}/{fourb['FPR@95']:5.2f} | "
            f"{per_ds['places']['FPR@95']:6.2f} {per_ds['textures']['FPR@95']:6.2f} {per_ds['openimage_o']['FPR@95']:6.2f}"
        )
        row = {
            "method": name,
            "plant_ratio": wstats["plant_ratio"],
            "intra_nn_cos": wstats["intra_nn_cos_mean"],
            "Near_AUROC": nb["AUROC"],
            "Near_FPR95": nb["FPR@95"],
            "Far_AUROC": fb["AUROC"],
            "Far_FPR95": fb["FPR@95"],
            "Four_AUROC": fourb["AUROC"],
            "Four_FPR95": fourb["FPR@95"],
        }
        for ds in OOD_DATASETS:
            row[f"{ds}_AUROC"] = per_ds[ds]["AUROC"]
            row[f"{ds}_FPR95"] = per_ds[ds]["FPR@95"]
            row[f"{ds}_ood_lt035"] = per_ds[ds]["ood_below_035"]
            row[f"{ds}_id_lt035"] = per_ds[ds]["id_below_035"]
        rows.append(row)

    with open(os.path.join(out_dir, "s_mmr_offline.json"), "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    with open(os.path.join(out_dir, "s_mmr_offline.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"\nDone in {time.time() - t0:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()
