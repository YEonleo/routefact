"""
Step 0 — Train the HallucinationProbe.

Workflow:
  1. Load base model.
  2. Load TriviaQA / TruthfulQA and generate answers with greedy decoding.
  3. Label each generation as hallucinated (label=1) or correct (label=0)
     using token-F1 threshold.
  4. Fit the probe on the labelled hidden states.
  5. Save probe checkpoint.

Usage:
    python experiments/train_probe.py \
        --model  meta-llama/Llama-2-7b-hf \
        --dataset truthfulqa \
        --n_samples 400 \
        --probe_type logistic \
        --output  checkpoints/probe_llama2_7b.pkl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.model_wrapper import ModelWrapper
from src.baselines.greedy import GreedyDecoder
from src.data.loaders import load_truthfulqa, load_triviaqa, build_probe_training_data
from src.eval.metrics import token_f1
from src.router.probe import HallucinationProbe


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="meta-llama/Llama-2-7b-hf")
    p.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    p.add_argument("--dataset", default="truthfulqa", choices=["truthfulqa", "triviaqa"])
    p.add_argument("--n_samples", type=int, default=400)
    p.add_argument("--probe_type", default="logistic", choices=["logistic", "mlp"])
    p.add_argument("--layers", nargs="+", type=int, default=[-1, -4, -8])
    p.add_argument("--output", default="checkpoints/probe.pkl")
    p.add_argument("--max_new_tokens", type=int, default=30)
    return p.parse_args()


def main():
    args = parse_args()
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[train_probe] Loading model: {args.model}")
    wrapper = ModelWrapper(args.model, dtype=args.dtype, layers=args.layers)

    print(f"[train_probe] Loading dataset: {args.dataset} (n={args.n_samples})")
    tokenizer = wrapper.tokenizer
    if args.dataset == "truthfulqa":
        items = load_truthfulqa(max_samples=args.n_samples, tokenizer=tokenizer)
    else:
        items = load_triviaqa(max_samples=args.n_samples, tokenizer=tokenizer)

    greedy = GreedyDecoder(wrapper, max_new_tokens=args.max_new_tokens)

    print("[train_probe] Generating answers with greedy decoder...")
    outputs = []
    for i, item in enumerate(items):
        if i % 50 == 0:
            print(f"  {i}/{len(items)}", flush=True)
        out = greedy.generate(item["prompt"])
        outputs.append(out)

    # Label: token_f1 < 0.5 → hallucinated
    references = [item["references"] for item in items]
    prompts, labels = build_probe_training_data(items, outputs, references)

    n_pos = sum(labels)
    print(
        f"[train_probe] Probe data: {len(labels)} samples, "
        f"{n_pos} hallucinated ({n_pos/len(labels)*100:.1f}%)"
    )

    probe = HallucinationProbe(wrapper, layers=args.layers, probe_type=args.probe_type)
    probe.fit(prompts, labels)
    probe.save(str(out_path))
    print(f"[train_probe] Probe saved to {out_path}")

    # Quick eval on training set (sanity check)
    scored = probe.batch_score(prompts[:100])
    risks = [r for r, _ in scored]
    from sklearn.metrics import roc_auc_score
    try:
        auc = roc_auc_score(labels[:100], risks)
        print(f"[train_probe] Train-set ROC-AUC (first 100): {auc:.3f}")
    except Exception:
        pass


if __name__ == "__main__":
    main()
