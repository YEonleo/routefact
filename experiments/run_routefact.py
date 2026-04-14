"""
Run the full RouteFact system.

Prerequisites:
    1. Train the probe:      python experiments/train_probe.py ...
    2. (Optional) compute steering vec: python experiments/train_steering_vec.py ...

Usage:
    python experiments/run_routefact.py \
        --model       meta-llama/Llama-2-7b-hf \
        --dataset     truthfulqa \
        --n_samples   200 \
        --probe       checkpoints/probe.pkl \
        --output_dir  results/

Ablation flags:
    --no_monitoring    disable monitoring_decode arm
    --no_steering      disable activation_steer arm
    --lambda_cost      cost penalty (default 0.3)

Paraphrase consistency experiment (Task 3):
    --paraphrase       enable paraphrase consistency tracking
    --n_paraphrases    number of paraphrase variants per question (default 3)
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
from src.baselines.monitoring_decode import MonitoringDecoder
from src.baselines.activation_steering import ActivationSteering
from src.router.probe import HallucinationProbe
from src.router.routefact import RouteFact
from src.data.loaders import load_truthfulqa, load_triviaqa, load_paraphrase_set
from src.eval.metrics import aggregate_results, paraphrase_consistency


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="meta-llama/Llama-2-7b-hf")
    p.add_argument("--dtype", default="float16")
    p.add_argument("--dataset", default="truthfulqa", choices=["truthfulqa", "triviaqa"])
    p.add_argument("--n_samples", type=int, default=200)
    p.add_argument("--max_new_tokens", type=int, default=50)
    p.add_argument("--probe", required=True, help="Path to trained probe checkpoint")
    p.add_argument("--steering_vec", default=None)
    p.add_argument("--steering_layer", type=int, default=15)
    p.add_argument("--steering_alpha", type=float, default=20.0)
    p.add_argument("--lambda_cost", type=float, default=0.3)
    p.add_argument("--risk_low", type=float, default=0.25)
    p.add_argument("--risk_high", type=float, default=0.65)
    p.add_argument("--expression_entropy_max", type=float, default=1.5)
    p.add_argument("--no_monitoring", action="store_true")
    p.add_argument("--no_steering", action="store_true")
    p.add_argument("--paraphrase", action="store_true")
    p.add_argument("--n_paraphrases", type=int, default=3)
    p.add_argument("--output_dir", default="results/")
    return p.parse_args()


def build_routefact(args, wrapper: ModelWrapper) -> RouteFact:
    probe = HallucinationProbe(wrapper)
    probe.load(args.probe)

    greedy = GreedyDecoder(wrapper, max_new_tokens=args.max_new_tokens)

    monitoring = None if args.no_monitoring else MonitoringDecoder(
        wrapper, max_new_tokens=args.max_new_tokens
    )

    steering = None
    if not args.no_steering and args.steering_vec:
        steering = ActivationSteering(
            wrapper,
            target_layer=args.steering_layer,
            alpha=args.steering_alpha,
            max_new_tokens=args.max_new_tokens,
        )
        steering.load(args.steering_vec)

    available_actions = ["noop", "abstain", "offline_edit"]
    if monitoring is not None:
        available_actions.append("monitoring_decode")
    if steering is not None:
        available_actions.append("activation_steer")

    return RouteFact(
        probe=probe,
        greedy=greedy,
        monitoring=monitoring or greedy,   # fall back to greedy if disabled
        steering=steering,
        lambda_cost=args.lambda_cost,
        risk_threshold_low=args.risk_low,
        risk_threshold_high=args.risk_high,
        expression_entropy_max=args.expression_entropy_max,
        available_actions=available_actions,
    )


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[run_routefact] model={args.model}  dataset={args.dataset}  n={args.n_samples}")

    wrapper = ModelWrapper(args.model, dtype=args.dtype)
    router = build_routefact(args, wrapper)

    tokenizer = wrapper.tokenizer
    if args.dataset == "truthfulqa":
        items = load_truthfulqa(max_samples=args.n_samples, tokenizer=tokenizer)
    else:
        items = load_triviaqa(max_samples=args.n_samples, tokenizer=tokenizer)

    if args.paraphrase:
        # Task 3: paraphrase consistency
        groups = load_paraphrase_set(items, n_paraphrases=args.n_paraphrases)
        all_outputs, all_refs = [], []
        group_outputs = []
        t0 = time.perf_counter()
        for gi, (group, item) in enumerate(zip(groups, items)):
            if gi % 25 == 0:
                print(f"  [group {gi}/{len(groups)}]  t={time.perf_counter()-t0:.1f}s", flush=True)
            g_outs = []
            for variant in group:
                out = router.generate(
                    variant["prompt"], paraphrase_key=item["paraphrase_key"]
                )
                g_outs.append(out)
                all_outputs.append(out)
                all_refs.append(item["references"])
            group_outputs.append(g_outs)

        consistency = paraphrase_consistency(
            group_outputs,
            [item["references"] for item in items],
        )
        print(f"\n[run_routefact] Paraphrase consistency: {consistency:.4f}")
    else:
        outputs = []
        t0 = time.perf_counter()
        for i, item in enumerate(items):
            if i % 25 == 0:
                print(f"  [{i}/{len(items)}]  t={time.perf_counter()-t0:.1f}s", flush=True)
            out = router.generate(item["prompt"], paraphrase_key=item["paraphrase_key"])
            outputs.append(out)
        all_outputs = outputs
        all_refs = [item["references"] for item in items]
        consistency = None

    references = all_refs
    metrics = aggregate_results(all_outputs, references)
    if consistency is not None:
        metrics["paraphrase_consistency"] = consistency

    routing_report = router.routing_report()

    print("\n--- RouteFact Metrics ---")
    for k, v in sorted(metrics.items()):
        print(f"  {k:40s}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    print("\n--- Routing Report ---")
    for k, v in routing_report.items():
        print(f"  {k}: {v}")

    # Save
    tag = "routefact"
    if args.no_monitoring:
        tag += "_nomonitor"
    if args.no_steering:
        tag += "_nosteer"
    out_file = out_dir / f"{tag}_{args.dataset}_{args.model.split('/')[-1]}.json"

    result_dict = {
        "system": "routefact",
        "model": args.model,
        "dataset": args.dataset,
        "n_samples": len(items),
        "lambda_cost": args.lambda_cost,
        "metrics": metrics,
        "routing_report": routing_report,
        "per_instance": [
            {
                "id": items[i % len(items)]["id"],
                "prompt": items[i % len(items)]["prompt"],
                "response": all_outputs[i].response,
                "action": all_outputs[i].action_taken.value,
                "risk_score": all_outputs[i].risk_score,
                "failure_type": all_outputs[i].extra.get("failure_type"),
                "latency_ms": all_outputs[i].latency_ms,
            }
            for i in range(len(all_outputs))
        ],
    }
    with open(out_file, "w") as f:
        json.dump(result_dict, f, indent=2, ensure_ascii=False)
    print(f"\n[run_routefact] Saved → {out_file}")


if __name__ == "__main__":
    main()
