"""Resumable official InterNeg cross-benchmark runner for all 5 ablation configs.

Configs:
  1. orig                     (official baseline)
  2. hard75                   (static hard cosine dedup tau=0.75)
  3. D1_causal                (dynamic causal no-self-scoring)
  4. hard75_D1_causal         (static hard75 + dynamic D1 causal)
  5. hard75_D1_causal_D2      (static hard75 + dynamic D1 causal + D2 k=5, beta=0.5)

Automatically skips any job whose output ood.csv already exists, cleans incomplete dirs,
retries once on transient Windows DataLoader OSError, and prints compact per-job metrics.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
INTERNEG_DIR = os.path.join(PROJECT_ROOT, "InterNeg")
PYTHON_EXE = r"D:\Software\Miniconda\envs\InterNeg\python.exe"
OUT_ROOT = os.path.join(PROJECT_ROOT, "research", "outputs", "full_benchmarks")

EXP_PREFIX = "imagenet_fixedclip_inter_negoodprompt_test_ood_ood_clip_tta_oneoodpromptdevelop_"

CONFIG_YAMLS = {
    "orig": [],
    "hard75": ["../research/configs/dedup_static_both75.yml"],
    "D1_causal": ["../research/configs/d1_causal.yml"],
    "hard75_D1_causal": ["../research/configs/hard75_d1_causal.yml"],
    "hard75_D1_causal_D2": ["../research/configs/hard75_d1_causal_d2_k5_b05.yml"],
}

PHASES = {
    "A": [
        ("orig", "openimage", "configs/datasets/imagenet/imagenet_openood_far.yml", "../research/configs/openimage_only.yml", 5),
        ("orig", "ssb_hard", "configs/datasets/imagenet/imagenet_openood_near.yml", "../research/configs/ssb_hard_only.yml", 1),
    ],
    "B": [
        ("hard75_D1_causal", "far", "configs/datasets/imagenet/imagenet_openood_far.yml", None, 5),
        ("hard75_D1_causal", "sun_places", "configs/datasets/imagenet/imagenet_traditional_four_ood.yml", "../research/configs/sun_places_only.yml", 5),
        ("hard75_D1_causal", "ssb_hard", "configs/datasets/imagenet/imagenet_openood_near.yml", "../research/configs/ssb_hard_only.yml", 1),
        ("hard75_D1_causal_D2", "far", "configs/datasets/imagenet/imagenet_openood_far.yml", None, 5),
        ("hard75_D1_causal_D2", "sun_places", "configs/datasets/imagenet/imagenet_traditional_four_ood.yml", "../research/configs/sun_places_only.yml", 5),
        ("hard75_D1_causal_D2", "ssb_hard", "configs/datasets/imagenet/imagenet_openood_near.yml", "../research/configs/ssb_hard_only.yml", 1),
    ],
    "C": [
        ("hard75", "far", "configs/datasets/imagenet/imagenet_openood_far.yml", None, 5),
        ("hard75", "sun_places", "configs/datasets/imagenet/imagenet_traditional_four_ood.yml", "../research/configs/sun_places_only.yml", 5),
        ("hard75", "ssb_hard", "configs/datasets/imagenet/imagenet_openood_near.yml", "../research/configs/ssb_hard_only.yml", 1),
        ("D1_causal", "far", "configs/datasets/imagenet/imagenet_openood_far.yml", None, 5),
        ("D1_causal", "sun_places", "configs/datasets/imagenet/imagenet_traditional_four_ood.yml", "../research/configs/sun_places_only.yml", 5),
        ("D1_causal", "ssb_hard", "configs/datasets/imagenet/imagenet_openood_near.yml", "../research/configs/ssb_hard_only.yml", 1),
    ],
}


def run_job(cfg_name: str, ds_tag: str, base_ds_yml: str, override_ds_yml, group_num: int):
    mark = f"FULL_{cfg_name}_{ds_tag}_g{group_num}"
    exp_dir = os.path.join(OUT_ROOT, f"{EXP_PREFIX}{mark}")
    csv_path = os.path.join(exp_dir, "ood.csv")
    if os.path.exists(csv_path):
        print(f"[SKIP] {mark} already complete -> {csv_path}", flush=True)
        with open(csv_path, "r", encoding="utf-8") as f:
            for line in f:
                print("   " + line.strip(), flush=True)
        return

    configs = [
        base_ds_yml,
        "configs/networks/fixed_clip.yml",
        "configs/pipelines/test/test_fsood.yml",
        "configs/preprocessors/base_preprocessor.yml",
        "configs/postprocessors/mcm.yml",
    ]
    if override_ds_yml:
        configs.append(override_ds_yml)
    configs += CONFIG_YAMLS[cfg_name]

    cmd = [
        PYTHON_EXE,
        "main.py",
        "--config",
        *configs,
        "--dataset.test.batch_size", "256",
        "--ood_dataset.batch_size", "256",
        "--dataset.num_classes", "3000",
        "--ood_dataset.num_classes", "3000",
        "--evaluator.name", "ood_clip_tta",
        "--network.name", "fixedclip_inter_negoodprompt",
        "--network.backbone.ood_number", "2000",
        "--network.backbone.name", "ViT-B/16",
        "--network.backbone.text_prompt", "nice",
        "--network.backbone.text_center", "True",
        "--network.pretrained", "False",
        "--postprocessor.APS_mode", "False",
        "--postprocessor.name", "oneoodpromptdevelop",
        "--postprocessor.postprocessor_args.group_num", str(group_num),
        "--postprocessor.postprocessor_args.random_permute", "True",
        "--postprocessor.postprocessor_args.extra_text_length", "2000",
        "--postprocessor.postprocessor_args.thres", "0.35",
        "--postprocessor.postprocessor_args.tau", "1.0",
        "--postprocessor.postprocessor_args.in_score", "sum",
        "--num_gpus", "1",
        "--num_workers", "4",
        "--seed", "0",
        "--merge_option", "merge",
        "--output_dir", "../research/outputs/full_benchmarks/",
        "--mark", mark,
    ]

    for attempt in (1, 2):
        if os.path.exists(exp_dir) and not os.path.exists(csv_path):
            shutil.rmtree(exp_dir, ignore_errors=True)
        print(f"\n[START] {mark} (group_num={group_num}, attempt={attempt})", flush=True)
        t0 = time.time()
        proc = subprocess.run(cmd, cwd=INTERNEG_DIR, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        dt = time.time() - t0
        if proc.returncode == 0 and os.path.exists(csv_path):
            print(f"[DONE] {mark} in {dt:.1f}s", flush=True)
            with open(csv_path, "r", encoding="utf-8") as f:
                for line in f:
                    print("   " + line.strip(), flush=True)
            return
        err_tail = proc.stderr[-1200:]
        print(f"[WARN] {mark} attempt {attempt} failed (rc={proc.returncode}, {dt:.1f}s):\n{err_tail}", flush=True)
        if attempt == 2:
            sys.exit(proc.returncode or 1)
        time.sleep(3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phases", nargs="+", default=["A"], choices=["A", "B", "C"])
    parser.add_argument("--only-config", type=str, default=None)
    args = parser.parse_args()
    os.makedirs(OUT_ROOT, exist_ok=True)
    for ph in args.phases:
        print(f"\n==================== PHASE {ph} ====================", flush=True)
        for job in PHASES[ph]:
            if args.only_config and job[0] != args.only_config:
                continue
            run_job(*job)


if __name__ == "__main__":
    main()
