#!/bin/bash
# Round 5:
#   - CIFAR-10:  new 4-member deep ensemble SGD no-mom (reference)
#   - CIFAR-100: baseline SGD, baseline SGD-packed, 4-member deep ensemble,
#                SGLD hot_3e-2 (nonpacked & packed & 4-member deep ensemble)
#
# All SGLD runs: T=3e-2, burn_in=150, n_samples=25, interval=2, sampling_lr=1e-4
# Common: epochs=200, warmup=5, lr=0.1, batch=128
#
# Order picks compute risk ascending — #7 (deep-SGLD-ensemble, untested path)
# is last so an eval-side bug there costs only itself.

set -e

MODEL=resnet18
EPOCHS=200
BATCH=128
LR=0.1
WARMUP=5

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

COMMON_SGD="--model $MODEL --val_split 0.1 \
    --epochs $EPOCHS --batch_size $BATCH \
    --base_optimizer SGD --momentum 0 --learning_rate $LR \
    --warmup_epochs $WARMUP"

COMMON_SGLD="--model $MODEL --val_split 0.1 \
    --epochs $EPOCHS --batch_size $BATCH \
    --base_optimizer SGLD --learning_rate $LR \
    --warmup_epochs $WARMUP \
    --sgld_temperature 3e-2 \
    --burn_in_epochs 150 \
    --sgld_sample_interval 2 \
    --num_sgld_samples 25 \
    --sgld_sampling_lr 1e-4"

already_done_sgd() {
    # Detect final SGD checkpoint by model_name stem under the save dir.
    local dataset=$1
    local model_name=$2
    compgen -G "$SCRIPT_DIR/experiment_results/${dataset}_${MODEL}_no_SAM/mn=${model_name}-epoch=*.pth" > /dev/null
}

already_done_sgld() {
    local dataset=$1
    local name=$2
    local seed=$3
    [ -f "$SCRIPT_DIR/experiment_results/${dataset}_${MODEL}_no_SAM/sgld_samples_${name}_seed${seed}.txt" ]
}

banner() {
    echo ""
    echo "========================================"
    echo "$1"
    echo "========================================"
}

# ── #1  CIFAR-10 deep ensemble (4), SGD no-mom ─────────────
banner "[1/7] CIFAR-10  deep_ens4  SGD no-mom"
SEED=1000
if already_done_sgd cifar10 "resnet18_cifar10_SGD_nomom_ensemble"; then
    echo "[skip] CIFAR-10 deep_ens4 already present"
else
    python train.py $COMMON_SGD --dataset cifar10 --seed $SEED --ensemble
fi

# ── #2  CIFAR-100 SGD no-mom nonpacked (baseline) ─────────
banner "[2/7] CIFAR-100  sgd_nomom (nonpacked)"
SEED=1001
if already_done_sgd cifar100 "resnet18_cifar100_SGD_nomom"; then
    echo "[skip] CIFAR-100 sgd_nomom nonpacked already present"
else
    python train.py $COMMON_SGD --dataset cifar100 --seed $SEED
fi

# ── #3  CIFAR-100 SGD no-mom packed (baseline) ────────────
banner "[3/7] CIFAR-100  sgd_nomom (packed)"
SEED=1002
if already_done_sgd cifar100 "resnet18_cifar100_SGD_nomom_packed"; then
    echo "[skip] CIFAR-100 sgd_nomom packed already present"
else
    python train.py $COMMON_SGD --dataset cifar100 --seed $SEED --packed
fi

# ── #4  CIFAR-100 deep ensemble (4), SGD no-mom ───────────
banner "[4/7] CIFAR-100  deep_ens4  SGD no-mom"
SEED=1003
if already_done_sgd cifar100 "resnet18_cifar100_SGD_nomom_ensemble"; then
    echo "[skip] CIFAR-100 deep_ens4 already present"
else
    python train.py $COMMON_SGD --dataset cifar100 --seed $SEED --ensemble
fi

# ── #5  CIFAR-100 SGLD hot_3e-2, burn_in=150, nonpacked ────
banner "[5/7] CIFAR-100  sgld_hot3e-2_burn150  nonpacked"
NAME="${MODEL}_cifar100_SGLD"
SEED=1004
if already_done_sgld cifar100 "$NAME" "$SEED"; then
    echo "[skip] already done"
else
    python train.py $COMMON_SGLD --dataset cifar100 --seed $SEED
fi

# ── #6  CIFAR-100 SGLD hot_3e-2, burn_in=150, packed ───────
banner "[6/7] CIFAR-100  sgld_hot3e-2_burn150  packed"
NAME_P="${MODEL}_cifar100_SGLD_packed"
SEED=1005
if already_done_sgld cifar100 "$NAME_P" "$SEED"; then
    echo "[skip] already done"
else
    python train.py $COMMON_SGLD --dataset cifar100 --seed $SEED --packed
fi

# ── #7  CIFAR-100 SGLD hot_3e-2, burn_in=150, deep ensemble ─
# Risky / untested combo — last so a failure costs only itself.
banner "[7/7] CIFAR-100  sgld_hot3e-2_burn150  deep_ens4  (untested combo)"
NAME_E="${MODEL}_cifar100_SGLD_ensemble"
SEED=1006
if already_done_sgld cifar100 "$NAME_E" "$SEED"; then
    echo "[skip] already done"
else
    python train.py $COMMON_SGLD --dataset cifar100 --seed $SEED --ensemble
fi

echo ""
echo "Round 5 finished."
