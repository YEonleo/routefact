"""
Ablation study runner for RouteFact.

Runs the following configurations and saves a comparison table:
  1. routing=none  (oracle greedy — no routing)
  2. routing=probe_only  (probe without partial-response monitoring)
  3. routing=decode_only  (only monitoring_decode arm)
  4. routing=steer_only   (only activation_steer arm)
  5. routing=mixed        (full RouteFact with all arms)
  6. routing=cost_unaware (gain only, lambda=0)
  7. routing=oracle       (upper bound: use correct action based on ground truth)

Usage:
    python experiments/run_ablation.py \
        --model       meta-llama/Llama-2-7b-hf \
        --dataset     truthfulqa \
        --n_samples   200 \
        --probe       checkpoints/probe.pkl \
        --steering_vec checkpoints/steering_vec.pt \
        --output_dir  results/ablation/
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.model_wrapper import ModelWrapper
from src.baselines.greedy import GreedyDecoder
from src.baselines.monitoring_decode import MonitoringDecoder
from src.baselines.activation_steering import ActivationSteering
from src.router.probe import HallucinationProbe
from src.router.routefact import RouteFact
from src.data.loaders import load_truthfulqa, load_triviaqa
from src.eval.metrics import aggregate_results


ABLATION_CONFIGS = {
    "decode_only": {
        "available_actions": ["noop", "monitoring_decode", "abstain"],
        "lambda_cost": 0.3,
    },
    "steer_only": {
        "available_actions": ["noop", "activation_steer", "abstain"],
        "lambda_cost": 0.3,
    },
    "mixed_no_cost": {
        "available_actions": ["noop", "monitoring_decode", "activation_steer", "abstain", "offline_edit"],
        "lambda_cost": 0.0,   # cost-unaware
    },
    "mixed_full": {
        "available_actions": ["noop", "monitoring_decode", "activation_steer", "abstain", "offline_edit"],
        "lambda_cost": 0.3,
    },
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="meta-llama/Llama-2-7b-hf")
    p.add_argument("--dtype", default="float16")
    p.add_argument("--dataset", default="truthfulqa", choices=["truthfulqa", "triviaqa"])
    p.add_argument("--n_samples", type=int, default=200)
    p.add_argument("--max_new_tokens", type=int, default=50)
    p.add_argument("--probe", required=True)
    p.add_argument("--steering_vec", default=None)
    p.add_argument("--steering_layer", type=int, default=15)
    p.add_argument("--steering_alpha", type=float, default=20.0)
    p.add_argument("--output_dir", default="results/ablation/")
    return p.parse_args()


def run_config(
    name: str,
    cfg: dict,
    probe: HallucinationProbe,
    greedy: GreedyDecoder,
    monitoring: MonitoringDecoder,
    steering,
    items: list,
) -> dict:
    available = cfg["available_actions"]
    # Ensure we have the required arms
    if "activation_steer" in available and steering is None:
        available = [a for a in available if a != "activation_steer"]

    router = RouteFact(
        probe=probe,
        greedy=greedy,
        monitoring=monitoring,
        steering=steering,
        lambda_cost=cfg["lambda_cost"],
        available_actions=available,
    )

    outputs = []
    for item in items:
        out = router.generate(item["prompt"])
        outputs.append(out)

    references = [item["references"] for item in items]
    metrics = aggregate_results(outputs, references)
    metrics["routing_report"] = router.routing_report()
    print(f"  [{name}]  EM={metrics['em']:.3f}  F1={metrics['f1']:.3f}  "
          f"abstain={metrics['abstention_rate']:.3f}  interv={metrics['intervention_rate']:.3f}")
    return metrics


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[ablation] model={args.model}  dataset={args.dataset}  n={args.n_samples}")
    wrapper = ModelWrapper(args.model, dtype=args.dtype)

    probe = HallucinationProbe(wrapper)
    probe.load(args.probe)

    greedy = GreedyDecoder(wrapper, max_new_tokens=args.max_new_tokens)
    monitoring = MonitoringDecoder(wrapper, max_new_tokens=args.max_new_tokens)
    steering = None
    if args.steering_vec:
        steering = ActivationSteering(
            wrapper,
            target_layer=args.steering_layer,
            alpha=args.steering_alpha,
            max_new_tokens=args.max_new_tokens,
        )
        steering.load(args.steering_vec)

    tokenizer = wrapper.tokenizer
    if args.dataset == "truthfulqa":
        items = load_truthfulqa(max_samples=args.n_samples, tokenizer=tokenizer)
    else:
        items = load_triviaqa(max_samples=args.n_samples, tokenizer=tokenizer)

    # Baseline: greedy with no routing
    print("[ablation] Running greedy (no routing)...")
    greedy_outputs = [greedy.generate(item["prompt"]) for item in items]
    refs = [item["references"] for item in items]
    greedy_metrics = aggregate_results(greedy_outputs, refs)
    print(f"  [greedy]  EM={greedy_metrics['em']:.3f}  F1={greedy_metrics['f1']:.3f}")

    all_results = {"greedy_no_routing": greedy_metrics}

    print("[ablation] Running RouteFact ablations...")
    for name, cfg in ABLATION_CONFIGS.items():
        metrics = run_config(name, cfg, probe, greedy, monitoring, steering, items)
        all_results[name] = metrics

    # Save
    out_file = out_dir / f"ablation_{args.dataset}_{args.model.split('/')[-1]}.json"
    with open(out_file, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[ablation] Saved → {out_file}")

    # Print summary table
    print("\n=== Ablation Summary ===")
    header = f"{'Config':30s}  {'EM':>6}  {'F1':>6}  {'Abstain':>8}  {'Interv':>8}"
    print(header)
    print("-" * len(header))
    for name, m in all_results.items():
        if isinstance(m, dict) and "em" in m:
            print(f"  {name:28s}  {m['em']:6.3f}  {m['f1']:6.3f}  "
                  f"{m['abstention_rate']:8.3f}  {m['intervention_rate']:8.3f}")


if __name__ == "__main__":
    main()
