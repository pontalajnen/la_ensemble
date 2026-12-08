#!/usr/bin/env python3
"""Evaluate round-5: CIFAR-10 deep ensemble + CIFAR-100 baselines/SGLD.

Writes:
  - experiment_results/table_metrics/<name>.json per run
  - round5_results.csv (flat schema aligned with combined_resnet18_results.csv)

Idempotent on JSON.
"""

import csv
import glob
import json
import os
import shutil
import subprocess

MODEL        = "resnet18"
METRICS_DIR  = "experiment_results/table_metrics"
PATH_DIR     = "eval_path_files"
CSV_PATH     = "round5_results.csv"
EVAL_METRICS = ["clean_accuracy", "ECE", "nll",
                "OOD AUROC", "SHIFT ACCURACY", "SHIFT ECE"]


# (slug, dataset, model_type, kind, extras)
#   kind: "sgd_single" | "sgd_packed" | "sgd_ensemble" | "sgld"
#   extras: for sgld, dict(seed=..., name=..., max_samples=..., model_type=...)
RUNS = [
    # #1 CIFAR-10 deep ensemble reference (SGD no-mom ×4)
    dict(slug="c10_deep_ens4_nomom",
         dataset="cifar10",
         model_type="resnet18_ensemble",
         kind="sgd_ensemble",
         model_name="resnet18_cifar10_SGD_nomom_ensemble"),
    # #2 CIFAR-100 SGD nomom nonpacked
    dict(slug="c100_sgd_nomom",
         dataset="cifar100",
         model_type="resnet18",
         kind="sgd_single",
         model_name="resnet18_cifar100_SGD_nomom"),
    # #3 CIFAR-100 SGD nomom packed
    dict(slug="c100_sgd_nomom_packed",
         dataset="cifar100",
         model_type="resnet18_packed",
         kind="sgd_packed",
         model_name="resnet18_cifar100_SGD_nomom_packed"),
    # #4 CIFAR-100 deep ensemble
    dict(slug="c100_deep_ens4_nomom",
         dataset="cifar100",
         model_type="resnet18_ensemble",
         kind="sgd_ensemble",
         model_name="resnet18_cifar100_SGD_nomom_ensemble"),
    # #5 CIFAR-100 SGLD hot_3e-2 burn150 nonpacked
    dict(slug="c100_sgld_hot3e-2_burn150",
         dataset="cifar100",
         model_type="resnet18",
         kind="sgld",
         samples_stem="resnet18_cifar100_SGLD",
         seed=1004,
         max_samples=25),
    # #6 CIFAR-100 SGLD hot_3e-2 burn150 packed
    dict(slug="c100_sgld_hot3e-2_burn150_packed",
         dataset="cifar100",
         model_type="resnet18_packed",
         kind="sgld",
         samples_stem="resnet18_cifar100_SGLD_packed",
         seed=1005,
         max_samples=25),
    # #7 CIFAR-100 SGLD hot_3e-2 burn150 deep ensemble (risky combo)
    dict(slug="c100_sgld_hot3e-2_burn150_ens4",
         dataset="cifar100",
         model_type="resnet18_ensemble",
         kind="sgld",
         samples_stem="resnet18_cifar100_SGLD_ensemble",
         seed=1006,
         max_samples=25),
]


def find_sgd_checkpoint(dataset, model_name):
    """Pick the last-epoch SGD checkpoint (there are usually two saves —
    the renamed best and the last-epoch one; we use the last-epoch)."""
    save_dir = f"experiment_results/{dataset}_{MODEL}_no_SAM"
    patt = os.path.join(save_dir, f"mn={model_name}-epoch=*.pth")
    hits = sorted(glob.glob(patt))
    return hits[-1] if hits else None


def samples_path(dataset, stem, seed):
    return os.path.join(
        f"experiment_results/{dataset}_{MODEL}_no_SAM",
        f"sgld_samples_{stem}_seed{seed}.txt",
    )


def run_eval_sgd(cfg):
    slug         = cfg["slug"]
    dataset      = cfg["dataset"]
    model_type   = cfg["model_type"]
    model_name   = cfg["model_name"]

    ckpt = find_sgd_checkpoint(dataset, model_name)
    if ckpt is None:
        print(f"[warn] no SGD checkpoint for {slug} "
              f"(looked for mn={model_name}-epoch=*.pth)")
        return None

    path_file = f"round5_{slug}.txt"
    save_file = f"round5_{slug}.json"
    os.makedirs(PATH_DIR, exist_ok=True)
    with open(os.path.join(PATH_DIR, path_file), "w") as f:
        f.write(ckpt + "\n")

    result_path = os.path.join(METRICS_DIR, save_file)
    if os.path.exists(result_path):
        print(f"[skip] {save_file}")
    else:
        cmd = ["python", "evaluate.py",
               "--save_file_name", save_file,
               "--model_path_file", path_file,
               "--model_type",     model_type,
               "--dataset",        dataset,
               "--batch_size",     "128",
               "--no-eval_train"]
        print(f"\n{'='*60}\n[eval] {slug}  ({model_type} on {dataset})\n{'='*60}")
        if subprocess.run(cmd).returncode != 0 or not os.path.exists(result_path):
            return None

    with open(result_path) as f:
        return next(iter(json.load(f).values()))


def run_eval_sgld(cfg):
    slug        = cfg["slug"]
    dataset     = cfg["dataset"]
    model_type  = cfg["model_type"]
    stem        = cfg["samples_stem"]
    seed        = cfg["seed"]
    max_samples = cfg["max_samples"]

    src = samples_path(dataset, stem, seed)
    if not os.path.exists(src):
        print(f"[warn] no SGLD samples file for {slug}: {src}")
        return None

    path_file = f"round5_{slug}.txt"
    save_file = f"round5_{slug}.json"
    os.makedirs(PATH_DIR, exist_ok=True)
    shutil.copy(src, os.path.join(PATH_DIR, path_file))

    result_path = os.path.join(METRICS_DIR, save_file)
    if os.path.exists(result_path):
        print(f"[skip] {save_file}")
    else:
        cmd = ["python", "evaluate.py",
               "--save_file_name", save_file,
               "--model_path_file", path_file,
               "--model_type",     model_type,
               "--dataset",        dataset,
               "--batch_size",     "128",
               "--sgld_ensemble",
               "--max_sgld_samples", str(max_samples),
               "--no-eval_train",
               "--no-eval_shift",
               "--no-eval_ood"]
        print(f"\n{'='*60}\n[eval] {slug}  ({model_type} on {dataset}, "
              f"SGLD ensemble n={max_samples})\n{'='*60}")
        if subprocess.run(cmd).returncode != 0 or not os.path.exists(result_path):
            return None

    with open(result_path) as f:
        return next(iter(json.load(f).values()))


def main():
    os.makedirs(METRICS_DIR, exist_ok=True)
    os.makedirs(PATH_DIR,    exist_ok=True)

    fieldnames = ["slug", "dataset", "model_type", "kind"] + EVAL_METRICS
    with open(CSV_PATH, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for cfg in RUNS:
            kind = cfg["kind"]
            m = (run_eval_sgld(cfg) if kind == "sgld"
                 else run_eval_sgd(cfg)) or {}
            row = {"slug": cfg["slug"],
                   "dataset": cfg["dataset"],
                   "model_type": cfg["model_type"],
                   "kind": kind}
            for k in EVAL_METRICS:
                v = m.get(k)
                row[k] = f"{v:.4f}" if isinstance(v, (int, float)) else ""
            w.writerow(row)
            f.flush()

    # Compact summary at the end
    print("\n=== Round 5 summary ===")
    print(f"{'slug':38s} {'dataset':8s} {'acc':>7s} {'ECE%':>7s} "
          f"{'NLL':>7s} {'OOD':>7s}")
    def _f(s):
        return f"{float(s):7.3f}" if s else "      —"
    for r in csv.DictReader(open(CSV_PATH)):
        if r["clean_accuracy"]:
            print(f"{r['slug']:38s} {r['dataset']:8s} "
                  f"{float(r['clean_accuracy']):7.4f} "
                  f"{_f(r['ECE'])} {_f(r['nll'])} {_f(r['OOD AUROC'])}")
    print(f"\nCSV: {CSV_PATH}")


if __name__ == "__main__":
    main()
