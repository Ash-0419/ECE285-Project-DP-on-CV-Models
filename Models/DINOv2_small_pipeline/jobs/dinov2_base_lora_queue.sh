#!/bin/bash
# DP-LoRA with dinov2_fitz.py (DINOv2-base). Start one worker per GPU; they share the queue.
# usage: [SEEDS="3 4"] bash jobs/dinov2_base_lora_queue.sh GPU [MEM_FRAC]
GPU=$1; MEM=${2:-0.18}; OUT=results/fitz_dinov2_base/lora; mkdir -p $OUT/.locks logs
for SEED in ${SEEDS:-0 1 2}; do for EPS in 8 1 3 inf; do
  E=$EPS; [ "$EPS" != inf ] && E=$EPS.0
  [ -f $OUT/lora_eps${E}_seed$SEED.json ] && continue
  mkdir $OUT/.locks/eps${EPS}_s$SEED 2>/dev/null || continue   # another worker has it
  echo "$(date +%T) gpu$GPU start eps=$EPS seed=$SEED"
  .venv/bin/python -I src/run_dinov2_fitz.py --gpu $GPU --mem_frac $MEM -- --method lora \
    --model facebook/dinov2-base --epsilon $EPS --seed $SEED --csv meta/fitzpatrick17k.csv \
    --img-dir fitzpatrick17k/data/finalfitz17k --out $OUT > logs/dinov2_base_lora_eps${EPS}_s$SEED.log 2>&1 \
    && echo "$(date +%T) gpu$GPU done  eps=$EPS seed=$SEED" || echo "$(date +%T) gpu$GPU FAILED eps=$EPS seed=$SEED"
done; done
