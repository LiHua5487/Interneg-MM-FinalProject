"""Exp-02: Composable modular ablation (Anti-Collision Filter + POS Quota + Dedup + Stratified Grouping).

Tests each module individually and in clean combinations on cached ViT-B/16 features
across all 7 OOD datasets (Four-OOD, Near-OOD, Far-OOD).

Outputs under research/outputs/exp02_modular_ablation/:
  - summary_metrics.csv
  - wordset_stats.csv
  - full_results.json
"""
import csv
import json
import os
import sys
import time

import numpy as np
import torch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
INTERNEG_DIR = os.path.join(PROJECT_ROOT, "InterNeg")
sys.path.insert(0, INTERNEG_DIR)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "research", "scripts"))

from openood.evaluators.metrics import compute_all_metrics
from offline_static_analysis import BENCHMARKS, OOD_DATASETS, compute_wordset_stats, load_caches
from selection_modules import (
    SelectionConfig,
    build_group_permutation,
    compute_t2t_max_sim,
    run_modular_selection,
)


@torch.no_grad()
def evaluate_with_grouping(adj_idx, noun_idx, text_data, img_data, id_pos_logits, group_mode="random", device="cuda"):
    logit_scale = text_data["logit_scale"]
    neg_feats = torch.cat(
        [
            text_data["adj_text_features"][adj_idx],
            text_data["noun_text_features"][noun_idx],
        ],
        dim=0,
    ).float().to(device)

    perm_by_g = {
        g: build_group_permutation(len(adj_idx), len(noun_idx), g, mode=group_mode, device=device)
        for g in (5, 1)
    }

    def score_ds(name):
        feats = img_data[name]["features"].float()
        pos_l = id_pos_logits[name]
        confs = {5: [], 1: []}
        preds = []
        for s in range(0, feats.size(0), 2048):
            fb = feats[s : s + 2048].to(device)
            pb = pos_l[s : s + 2048].to(device)
            nl = logit_scale * (fb @ neg_feats.t())
            preds.append(pb.argmax(dim=1).cpu())
            lse_pos = torch.logsumexp(pb, dim=1, keepdim=True)
            for g in (5, 1):
                eff, perm = perm_by_g[g]
                nl_g = nl[:, perm].reshape(fb.size(0), g, -1)
                lse_neg = torch.logsumexp(nl_g, dim=2)
                confs[g].append(torch.sigmoid(lse_pos - lse_neg).mean(dim=1).cpu())
        return torch.cat(preds).numpy(), {g: torch.cat(confs[g]).numpy() for g in (5, 1)}

    id_pred, id_confs = score_ds("imagenet")
    id_labels = img_data["imagenet"]["labels"].numpy()

    per_ds = {}
    for ds in OOD_DATASETS:
        g = 1 if ds in ("ninco", "ssb_hard") else 5
        ood_pred, ood_confs = score_ds(ds)
        ic, oc = id_confs[g], ood_confs[g]
        conf = np.concatenate([ic, oc])
        pred = np.concatenate([id_pred, ood_pred])
        label = np.concatenate([id_labels, -np.ones(len(oc), dtype=np.int64)])
        fpr95, auroc, aupr_in, aupr_out, acc = compute_all_metrics(conf, label, pred)
        per_ds[ds] = {
            "FPR@95": round(fpr95 * 100, 2),
            "AUROC": round(auroc * 100, 2),
            "ood_lt035": round(float((oc < 0.35).mean() * 100), 2),
            "id_lt035": round(float((ic < 0.35).mean() * 100), 2),
        }

    bench = {}
    for b_name, (ds_list, _) in BENCHMARKS.items():
        bench[b_name] = {
            "FPR@95": round(float(np.mean([per_ds[d]["FPR@95"] for d in ds_list])), 2),
            "AUROC": round(float(np.mean([per_ds[d]["AUROC"] for d in ds_list])), 2),
            "ood_lt035": round(float(np.mean([per_ds[d]["ood_lt035"] for d in ds_list])), 2),
            "id_lt035": round(float(np.mean([per_ds[d]["id_lt035"] for d in ds_list])), 2),
        }
    return per_ds, bench


def main():
    t0 = time.time()
    out_dir = os.path.join(PROJECT_ROOT, "research", "outputs", "exp02_modular_ablation")
    os.makedirs(out_dir, exist_ok=True)

    text_data, img_data = load_caches()
    logit_scale = text_data["logit_scale"]
    id_text = text_data["id_text_features"].float()
    id_pos_logits = {
        name: logit_scale * (img_data[name]["features"].float() @ id_text.t())
        for name in ["imagenet"] + OOD_DATASETS
    }

    print("Computing text-to-text max similarity to 1,000 ID classnames...")
    t2t_adj = compute_t2t_max_sim(text_data["adj_text_features"], id_text)
    t2t_noun = compute_t2t_max_sim(text_data["noun_text_features"], id_text)
    print(f"  t2t_max quantiles (adj) : p50={t2t_adj.median():.3f}, p75={torch.quantile(t2t_adj,0.75):.3f}, p90={torch.quantile(t2t_adj,0.90):.3f}")
    print(f"  t2t_max quantiles (noun): p50={t2t_noun.median():.3f}, p75={torch.quantile(t2t_noun,0.75):.3f}, p90={torch.quantile(t2t_noun,0.90):.3f}")

    # Check the culprit words from our previous diagnostic!
    culprits = [("adj", "slipper-shaped"), ("adj", "bag-shaped"), ("noun", "penlight"), ("noun", "common corn salad"), ("noun", "tachymeter"), ("noun", "mission bells")]
    print("  Culprit word t2t_max_sim against ID classnames:")
    for pos, w in culprits:
        wlist = text_data[f"{pos}_words"]
        if w in wlist:
            idx = wlist.index(w)
            val = (t2t_adj if pos == "adj" else t2t_noun)[idx].item()
            print(f"    {pos}:{w:22s} -> t2t_max={val:.4f}")

    configs = [
        # Baseline
        SelectionConfig(name="B0_orig_mean"),
        SelectionConfig(name="B1_orig_stratified_grp", group_mode="stratified"),

        # Module 1 alone: Anti-collision t2t_max cap
        SelectionConfig(name="M1_t2t_cap82", t2t_max_cap_adj=0.82, t2t_max_cap_noun=0.82),
        SelectionConfig(name="M1_t2t_cap78", t2t_max_cap_adj=0.78, t2t_max_cap_noun=0.78),
        SelectionConfig(name="M1_t2t_cap75", t2t_max_cap_adj=0.75, t2t_max_cap_noun=0.75),

        # Module 2 alone: Higher adjective quota (no dedup)
        SelectionConfig(name="M2_adj500", adj_num=500),
        SelectionConfig(name="M2_adj800", adj_num=800),
        SelectionConfig(name="M2_adj1000", adj_num=1000),

        # Module 3 alone: Dedup (adj-only vs both)
        SelectionConfig(name="M3_dedup_adj75", dedup_tau_adj=0.75),
        SelectionConfig(name="M3_dedup_both75", dedup_tau_adj=0.75, dedup_tau_noun=0.75),

        # Module 1 + Module 3: Anti-collision + Dedup
        SelectionConfig(name="M13_t2t80_dedup_adj75", t2t_max_cap_adj=0.80, t2t_max_cap_noun=0.80, dedup_tau_adj=0.75),
        SelectionConfig(name="M13_t2t78_dedup_adj75", t2t_max_cap_adj=0.78, t2t_max_cap_noun=0.78, dedup_tau_adj=0.75),
        SelectionConfig(name="M13_t2t78_dedup_both75", t2t_max_cap_adj=0.78, t2t_max_cap_noun=0.78, dedup_tau_adj=0.75, dedup_tau_noun=0.75),
        SelectionConfig(name="M13_t2t75_dedup_both75", t2t_max_cap_adj=0.75, t2t_max_cap_noun=0.75, dedup_tau_adj=0.75, dedup_tau_noun=0.75),

        # Module 2 + Module 3: Higher adj quota + Dedup
        SelectionConfig(name="M23_adj500_dedup75", adj_num=500, dedup_tau_adj=0.75, dedup_tau_noun=0.75),
        SelectionConfig(name="M23_adj600_dedup75", adj_num=600, dedup_tau_adj=0.75, dedup_tau_noun=0.75),
        SelectionConfig(name="M23_adj800_dedup75", adj_num=800, dedup_tau_adj=0.75, dedup_tau_noun=0.75),

        # Full Composed: M1 (anti-collision) + M2 (adj quota) + M3 (dedup) + M4 (stratified grouping)
        SelectionConfig(name="M123_t78_adj500_d75", t2t_max_cap_adj=0.78, t2t_max_cap_noun=0.78, adj_num=500, dedup_tau_adj=0.75, dedup_tau_noun=0.75),
        SelectionConfig(name="M123_t75_adj500_d75", t2t_max_cap_adj=0.75, t2t_max_cap_noun=0.75, adj_num=500, dedup_tau_adj=0.75, dedup_tau_noun=0.75),
        SelectionConfig(name="M123_t78_adj600_d75", t2t_max_cap_adj=0.78, t2t_max_cap_noun=0.78, adj_num=600, dedup_tau_adj=0.75, dedup_tau_noun=0.75),
        SelectionConfig(name="M1234_t78_adj500_d75_str", t2t_max_cap_adj=0.78, t2t_max_cap_noun=0.78, adj_num=500, dedup_tau_adj=0.75, dedup_tau_noun=0.75, group_mode="stratified"),
        SelectionConfig(name="M1234_t78_adj291_d75a_str", t2t_max_cap_adj=0.78, t2t_max_cap_noun=0.78, dedup_tau_adj=0.75, group_mode="stratified"),
        SelectionConfig(name="M1234_t75_adj600_d78_str", t2t_max_cap_adj=0.75, t2t_max_cap_noun=0.75, adj_num=600, dedup_tau_adj=0.78, dedup_tau_noun=0.78, group_mode="stratified"),
    ]

    hdr = (
        f"\n{'Config':26s} | {'Adj':>4s} {'Plnt%':>5s} {'NNc':>5s} | "
        f"{'Four AU/FP':>11s} | {'Near AU/FP':>11s} | {'Far  AU/FP':>11s} | "
        f"{'SUN':>5s} {'Plc':>5s} {'iNat':>5s} {'Tex':>5s} {'NINC':>5s} {'OImg':>5s} | {'ID<35':>5s}"
    )
    print(hdr)
    print("-" * len(hdr))

    summary_rows = []
    wordset_rows = []
    full_res = {}

    for cfg in configs:
        a_idx, n_idx, meta = run_modular_selection(cfg, text_data, t2t_adj, t2t_noun)
        ws = compute_wordset_stats(a_idx, n_idx, text_data)
        pd, bn = evaluate_with_grouping(a_idx, n_idx, text_data, img_data, id_pos_logits, group_mode=cfg.group_mode)

        fb, nb, fab = bn["Four-OOD"], bn["Near-OOD"], bn["Far-OOD"]
        print(
            f"{cfg.name:26s} | {len(a_idx):4d} {ws['plant_ratio']:4.1f}% {ws['intra_nn_cos_mean']:.3f} | "
            f"{fb['AUROC']:5.2f}/{fb['FPR@95']:5.2f} | "
            f"{nb['AUROC']:5.2f}/{nb['FPR@95']:5.2f} | "
            f"{fab['AUROC']:5.2f}/{fab['FPR@95']:5.2f} | "
            f"{pd['sun']['FPR@95']:5.2f} {pd['places']['FPR@95']:5.2f} {pd['inaturalist']['FPR@95']:5.2f} "
            f"{pd['textures']['FPR@95']:5.2f} {pd['ninco']['FPR@95']:5.2f} {pd['openimage_o']['FPR@95']:5.2f} | "
            f"{pd['textures']['id_lt035']:4.2f}%"
        )

        row = {
            "config": cfg.name,
            "n_adj": len(a_idx),
            "plant_ratio": ws["plant_ratio"],
            "intra_nn_cos": ws["intra_nn_cos_mean"],
            "Four_AUROC": fb["AUROC"],
            "Four_FPR95": fb["FPR@95"],
            "Near_AUROC": nb["AUROC"],
            "Near_FPR95": nb["FPR@95"],
            "Far_AUROC": fab["AUROC"],
            "Far_FPR95": fab["FPR@95"],
        }
        for ds in OOD_DATASETS:
            row[f"{ds}_AUROC"] = pd[ds]["AUROC"]
            row[f"{ds}_FPR95"] = pd[ds]["FPR@95"]
            row[f"{ds}_ood_lt035"] = pd[ds]["ood_lt035"]
        summary_rows.append(row)
        wrow = {"config": cfg.name, **ws, **meta}
        wordset_rows.append(wrow)
        full_res[cfg.name] = {"meta": meta, "wordset": ws, "benchmarks": bn, "per_dataset": pd}

    with open(os.path.join(out_dir, "summary_metrics.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    with open(os.path.join(out_dir, "wordset_stats.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(wordset_rows[0].keys()))
        w.writeheader()
        w.writerows(wordset_rows)
    with open(os.path.join(out_dir, "full_results.json"), "w", encoding="utf-8") as f:
        json.dump(full_res, f, indent=2, ensure_ascii=False)

    print(f"\nSaved Exp-02 modular ablation to {out_dir} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
