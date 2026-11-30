#!/bin/bash
# DP linear probe with dinov2_fitz.py (DINOv2-base), all eps for each seed.
# usage: [SEEDS="0 1 2 3 4"] bash jobs/dinov2_base_lp_queue.sh GPU [MEM_FRAC] [perseed|fixed]
#   perseed = new split per seed (the default), fixed = one split from cache/splits.csv
GPU=$1; MEM=${2:-0.15}; MODE=${3:-perseed}; SEEDS=${SEEDS:-"0 1 2 3 4"}
if [ "$MODE" = fixed ]; then OUT=results/fitz_dinov2_base/linear_fixed; EXTRA="--fixed_split cache/splits.csv"
else OUT=results/fitz_dinov2_base/linear; EXTRA=""; fi
mkdir -p $OUT logs
for SEED in $SEEDS; do
  # fixed split means the same features for every seed, so reuse seed 0's
  if [ "$MODE" = fixed ] && [ $SEED != 0 ] && [ -f $OUT/feats_dinov2-base_seed0.pt ]; then
    ln -sf feats_dinov2-base_seed0.pt $OUT/feats_dinov2-base_seed$SEED.pt; fi
  for EPS in inf 8 3 1; do
    E=$EPS; [ "$EPS" != inf ] && E=$EPS.0
    [ -f $OUT/linear_eps${E}_seed$SEED.json ] && continue
    echo "$(date +%T) gpu$GPU start $MODE eps=$EPS seed=$SEED"
    .venv/bin/python -I src/run_dinov2_fitz.py --gpu $GPU --mem_frac $MEM $EXTRA -- --method linear \
      --model facebook/dinov2-base --epsilon $EPS --seed $SEED --csv meta/fitzpatrick17k.csv \
      --img-dir fitzpatrick17k/data/finalfitz17k --out $OUT > logs/dinov2_base_lp_${MODE}_eps${EPS}_s$SEED.log 2>&1 \
      && echo "$(date +%T) gpu$GPU done  $MODE eps=$EPS seed=$SEED" || echo "$(date +%T) gpu$GPU FAILED $MODE eps=$EPS seed=$SEED"
  done
done
