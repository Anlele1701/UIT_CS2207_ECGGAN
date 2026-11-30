#!/usr/bin/env bash
# Run the 10-fold experiments of the single-lead extension. Folds that already have predictions.csv are skipped,
# so the script can be restarted after an interruption.
#
#   ./run_all_folds.sh lead1    # ECGGAN-1 (+ Recon-1) and CNN1D-1
#   ./run_all_folds.sh lead12   # ECGGAN-12 (+ Recon-12)
#
# GAN schedules are matched by number of updates: one 12-lead epoch has ~12x the beats of a 1-lead epoch,
# so ECGGAN-1 uses the epoch-100 checkpoint (as in the original code) and ECGGAN-12 the epoch-8 checkpoint.
set -u
cd "$(dirname "$0")"

GROUP=${1:?usage: run_all_folds.sh lead1|lead12}
if [ -x .venv/bin/python ]; then PY=${PY:-.venv/bin/python}; else PY=${PY:-python}; fi
TAG=ext
RESULTS=./results
mkdir -p logs
export MPLBACKEND=Agg PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1

VAL_FOLDS=(9 10 1 2 3 4 5 6 7 8)

for val in "${VAL_FOLDS[@]}"; do
    test=$(( val % 10 + 1 ))
    fold="fold_val=${val}_test=${test}"

    if [ "$GROUP" = "lead1" ]; then
        if [ ! -f "$RESULTS/CNN1D-1/$fold/predictions.csv" ]; then
            echo "[$(date '+%F %T')] CNN1D-1 $fold"
            $PY baseline_cnn1d.py --val_fold "$val" --test_fold "$test" --results_dir "$RESULTS" \
                > "logs/CNN1D-1_${fold}.log" 2>&1 || echo "FAILED CNN1D-1 $fold"
        fi
        if [ ! -f "$RESULTS/ECGGAN-1/$fold/predictions.csv" ] || [ ! -f "$RESULTS/Recon-1/$fold/predictions.csv" ]; then
            echo "[$(date '+%F %T')] ECGGAN-1 $fold"
            $PY main.py --mode ECGGAN --dataset CPSC --num_leads 1 --val_fold "$val" --test_fold "$test" \
                --gan_epochs 101 --checkpoint_epoch 100 --tag "$TAG" --results_dir "$RESULTS" \
                > "logs/ECGGAN-1_${fold}.log" 2>&1 || echo "FAILED ECGGAN-1 $fold"
        fi
    elif [ "$GROUP" = "lead12" ]; then
        if [ ! -f "$RESULTS/ECGGAN-12/$fold/predictions.csv" ] || [ ! -f "$RESULTS/Recon-12/$fold/predictions.csv" ]; then
            echo "[$(date '+%F %T')] ECGGAN-12 $fold"
            $PY main.py --mode ECGGAN --dataset CPSC --num_leads 12 --val_fold "$val" --test_fold "$test" \
                --gan_epochs 9 --checkpoint_epoch 8 --tag "$TAG" --results_dir "$RESULTS" \
                > "logs/ECGGAN-12_${fold}.log" 2>&1 || echo "FAILED ECGGAN-12 $fold"
        fi
    else
        echo "unknown group: $GROUP"; exit 1
    fi
done
echo "[$(date '+%F %T')] done $GROUP"
