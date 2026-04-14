#!/usr/bin/env bash
# Full experiment pipeline for RouteFact
# Edit MODEL and OUTPUT_DIR before running.

set -e

MODEL="meta-llama/Llama-3.1-8B-Instruct"
# MODEL="mistralai/Mistral-7B-Instruct-v0.3"   # alternative
DATASET="truthfulqa"
N=200
MAX_TOKENS=50
DTYPE="bfloat16"   # bf16 for LLaMA-3.x
CKPT="checkpoints"
RESULTS="results"

mkdir -p "$CKPT" "$RESULTS"

echo "=== Step 1: Train activation steering vector ==="
python experiments/train_steering_vec.py \
    --model "$MODEL" \
    --dtype "$DTYPE" \
    --target_layer 16 \
    --n_pairs 200 \
    --output "$CKPT/steering_vec.pt"

echo ""
echo "=== Step 2: Train hallucination probe ==="
python experiments/train_probe.py \
    --model "$MODEL" \
    --dtype "$DTYPE" \
    --dataset "$DATASET" \
    --n_samples 400 \
    --probe_type logistic \
    --output "$CKPT/probe.pkl"

echo ""
echo "=== Step 3: Run baselines ==="
for BASELINE in greedy dola monitoring; do
    echo "  Baseline: $BASELINE"
    python experiments/run_baseline.py \
        --baseline "$BASELINE" \
        --model "$MODEL" \
        --dtype "$DTYPE" \
        --dataset "$DATASET" \
        --n_samples "$N" \
        --max_new_tokens "$MAX_TOKENS" \
        --output_dir "$RESULTS"
done

echo "  Baseline: activation_steering"
python experiments/run_baseline.py \
    --baseline activation_steering \
    --model "$MODEL" \
    --dtype "$DTYPE" \
    --dataset "$DATASET" \
    --n_samples "$N" \
    --max_new_tokens "$MAX_TOKENS" \
    --steering_vec "$CKPT/steering_vec.pt" \
    --output_dir "$RESULTS"

echo ""
echo "=== Step 4: Run RouteFact (full) ==="
python experiments/run_routefact.py \
    --model "$MODEL" \
    --dtype "$DTYPE" \
    --dataset "$DATASET" \
    --n_samples "$N" \
    --max_new_tokens "$MAX_TOKENS" \
    --probe "$CKPT/probe.pkl" \
    --steering_vec "$CKPT/steering_vec.pt" \
    --output_dir "$RESULTS"

echo ""
echo "=== Step 5: Paraphrase consistency (Task 3) ==="
python experiments/run_routefact.py \
    --model "$MODEL" \
    --dtype "$DTYPE" \
    --dataset "$DATASET" \
    --n_samples "$N" \
    --max_new_tokens "$MAX_TOKENS" \
    --probe "$CKPT/probe.pkl" \
    --steering_vec "$CKPT/steering_vec.pt" \
    --paraphrase \
    --n_paraphrases 3 \
    --output_dir "$RESULTS"

echo ""
echo "=== Step 6: Ablation study ==="
python experiments/run_ablation.py \
    --model "$MODEL" \
    --dtype "$DTYPE" \
    --dataset "$DATASET" \
    --n_samples "$N" \
    --probe "$CKPT/probe.pkl" \
    --steering_vec "$CKPT/steering_vec.pt" \
    --output_dir "$RESULTS/ablation"

echo ""
echo "All done. Results in $RESULTS/"
