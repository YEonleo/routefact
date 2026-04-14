"""
Run a single baseline and save results to JSON.

Supported baselines:
    greedy | contrastive_decoding | dola | monitoring | activation_steering

Usage:
    python experiments/run_baseline.py \
        --baseline greedy \
        --model    meta-llama/Llama-2-7b-hf \
        --dataset  truthfulqa \
        --n_samples 200 \
        --output_dir results/ \
        [--steering_vec checkpoints/steering_vec.pt]   # for activation_steering only
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.model_wrapper import ModelWrapper
from src.baselines.greedy import GreedyDecoder
from src.baselines.contrastive_decoding import ContrastiveDecoder
from src.baselines.dola import DoLaDecoder
from src.baselines.monitoring_decode import MonitoringDecoder
from src.baselines.activation_steering import ActivationSteering
from src.data.loaders import load_truthfulqa, load_triviaqa
from src.eval.metrics import aggregate_results


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", required=True,
                   choices=["greedy", "contrastive_decoding", "dola",
                            "monitoring", "activation_steering"])
    p.add_argument("--model", default="meta-llama/Llama-2-7b-hf")
    p.add_argument("--dtype", default="float16")
    p.add_argument("--dataset", default="truthfulqa", choices=["truthfulqa", "triviaqa"])
    p.add_argument("--n_samples", type=int, default=200)
    p.add_argument("--max_new_tokens", type=int, default=50)
    p.add_argument("--output_dir", default="results/")
    # CD args
    p.add_argument("--cd_alpha", type=float, default=0.1)
    p.add_argument("--cd_beta", type=float, default=0.5)
    # DoLa args
    p.add_argument("--dola_relative_top", type=float, default=0.1)
    p.add_argument("--dola_rep_penalty", type=float, default=1.2)
    # Monitoring args
    p.add_argument("--monitoring_entropy_threshold", type=float, default=2.0)
    # Steering args
    p.add_argument("--steering_vec", default=None)
    p.add_argument("--steering_layer", type=int, default=15)
    p.add_argument("--steering_alpha", type=float, default=20.0)
    return p.parse_args()


def build_generator(args, wrapper: ModelWrapper):
    if args.baseline == "greedy":
        return GreedyDecoder(wrapper, max_new_tokens=args.max_new_tokens)

    if args.baseline == "contrastive_decoding":
        return ContrastiveDecoder(
            expert=wrapper,
            alpha=args.cd_alpha,
            beta=args.cd_beta,
            max_new_tokens=args.max_new_tokens,
        )

    if args.baseline == "dola":
        return DoLaDecoder(
            wrapper,
            relative_top=args.dola_relative_top,
            repetition_penalty=args.dola_rep_penalty,
            max_new_tokens=args.max_new_tokens,
        )

    if args.baseline == "monitoring":
        return MonitoringDecoder(
            wrapper,
            entropy_threshold=args.monitoring_entropy_threshold,
            max_new_tokens=args.max_new_tokens,
        )

    if args.baseline == "activation_steering":
        steer = ActivationSteering(
            wrapper,
            target_layer=args.steering_layer,
            alpha=args.steering_alpha,
            max_new_tokens=args.max_new_tokens,
        )
        if args.steering_vec:
            steer.load(args.steering_vec)
        else:
            raise ValueError(
                "--steering_vec is required for activation_steering. "
                "Run train_steering_vec.py first."
            )
        return steer

    raise ValueError(f"Unknown baseline: {args.baseline}")


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[run_baseline] baseline={args.baseline}  model={args.model}  "
          f"dataset={args.dataset}  n={args.n_samples}")

    wrapper = ModelWrapper(args.model, dtype=args.dtype)
    generator = build_generator(args, wrapper)

    tokenizer = wrapper.tokenizer
    if args.dataset == "truthfulqa":
        items = load_truthfulqa(max_samples=args.n_samples, tokenizer=tokenizer)
    else:
        items = load_triviaqa(max_samples=args.n_samples, tokenizer=tokenizer)

    outputs = []
    t0 = time.perf_counter()
    for i, item in enumerate(items):
        if i % 25 == 0:
            elapsed = time.perf_counter() - t0
            print(f"  [{i}/{len(items)}]  elapsed={elapsed:.1f}s", flush=True)
        out = generator.generate(item["prompt"])
        outputs.append(out)

    references = [item["references"] for item in items]
    metrics = aggregate_results(outputs, references)

    print("\n--- Results ---")
    for k, v in sorted(metrics.items()):
        print(f"  {k:35s}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    # Save
    out_file = out_dir / f"{args.baseline}_{args.dataset}_{args.model.split('/')[-1]}.json"
    result_dict = {
        "baseline": args.baseline,
        "model": args.model,
        "dataset": args.dataset,
        "n_samples": len(items),
        "metrics": metrics,
        "per_instance": [
            {
                "id": items[i]["id"],
                "prompt": items[i]["prompt"],
                "response": outputs[i].response,
                "references": items[i]["references"],
                "action": outputs[i].action_taken.value,
                "latency_ms": outputs[i].latency_ms,
                "risk_score": outputs[i].risk_score,
            }
            for i in range(len(items))
        ],
    }
    with open(out_file, "w") as f:
        json.dump(result_dict, f, indent=2, ensure_ascii=False)
    print(f"\n[run_baseline] Saved → {out_file}")


if __name__ == "__main__":
    main()
