#!/usr/bin/env bash
# Localization of the reconstruction residual for all 10 folds. ECGGAN is retrained with the same settings as
# run_all_folds.sh (Generator checkpoints are not part of the results), then localization.py runs on the test set
# while the checkpoint exists. Folds that already have phase_stats.csv are skipped.
#
#   ./run_localization.sh lead1    # ECGGAN-1
#   ./run_localization.sh lead12   # ECGGAN-12
#   ./run_localization.sh aggregate
set -u
cd "$(dirname "$0")"

GROUP=${1:?usage: run_localization.sh lead1|lead12|aggregate}
if [ -x .venv/bin/python ]; then PY=${PY:-.venv/bin/python}; else PY=${PY:-python}; fi
TAG=ext
RESULTS=${RESULTS:-./results_loc}
STRIP_FOLD=9  # waveforms of this fold are kept for the example figures
mkdir -p logs
export MPLBACKEND=Agg PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1

case "$GROUP" in
    lead1) N=1; DATASET=CPSC_leadI; GAN_EPOCHS=101; CKPT=100 ;;
    lead12) N=12; DATASET=CPSC; GAN_EPOCHS=9; CKPT=8 ;;
    aggregate) exec $PY localization.py --aggregate --results_dir "$RESULTS" ;;
    *) echo "unknown group: $GROUP"; exit 1 ;;
esac

VAL_FOLDS=(9 10 1 2 3 4 5 6 7 8)

for val in "${VAL_FOLDS[@]}"; do
    test=$(( val % 10 + 1 ))
    fold="fold_val=${val}_test=${test}"
    [ -f "$RESULTS/localization/ECGGAN-$N/$fold/phase_stats.csv" ] && continue

    checkpoint=$(ls experiment/$DATASET/dataset_val=${val}_test=${test}/ECGGAN_log/*_${TAG}_*/epoch_${CKPT}_Generator_model.pkl 2>/dev/null)
    if [ -z "$checkpoint" ] || [ ! -f "$RESULTS/ECGGAN-$N/$fold/predictions.csv" ]; then
        echo "[$(date '+%F %T')] ECGGAN-$N $fold"
        $PY main.py --mode ECGGAN --dataset CPSC --num_leads "$N" --val_fold "$val" --test_fold "$test" \
            --gan_epochs "$GAN_EPOCHS" --checkpoint_epoch "$CKPT" --tag "$TAG" --results_dir "$RESULTS" \
            > "logs/loc_ECGGAN-${N}_${fold}.log" 2>&1 || { echo "FAILED ECGGAN-$N $fold"; continue; }
    fi

    echo "[$(date '+%F %T')] localization ECGGAN-$N $fold"
    strips=()
    [ "$val" = "$STRIP_FOLD" ] && strips=(--save_strips)
    $PY localization.py --num_leads "$N" --val_fold "$val" --test_fold "$test" --checkpoint_epoch "$CKPT" \
        --tag "$TAG" --results_dir "$RESULTS" "${strips[@]+"${strips[@]}"}" \
        >> "logs/loc_ECGGAN-${N}_${fold}.log" 2>&1 || echo "FAILED localization ECGGAN-$N $fold"
done
echo "[$(date '+%F %T')] done $GROUP"
