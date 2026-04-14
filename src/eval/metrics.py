"""
Evaluation metrics for RouteFact experiments.

Metrics:
  - exact_match / token_f1      (short-form factuality)
  - abstention_rate              (fraction of ABSTAIN actions)
  - intervention_rate            (fraction of non-NOOP actions)
  - compute_entropy              (per-token entropy stats)
  - paraphrase_consistency       (agreement across paraphrase sets)
  - aggregate_results            (summary dict for all baselines)
"""

from __future__ import annotations

import re
import string
from collections import Counter
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..baselines.base import FailureAction, GenerationOutput


# ------------------------------------------------------------------
# String normalization helpers (following TriviaQA / TruthfulQA style)
# ------------------------------------------------------------------

def _normalize(text: str) -> str:
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = " ".join(text.split())
    return text


def _tokenize(text: str) -> List[str]:
    return _normalize(text).split()


# ------------------------------------------------------------------
# Per-instance metrics
# ------------------------------------------------------------------

def exact_match(prediction: str, references: List[str]) -> float:
    """1.0 if prediction matches any reference (after normalization)."""
    pred = _normalize(prediction)
    return float(any(pred == _normalize(r) for r in references))


def token_f1(prediction: str, references: List[str]) -> float:
    """Max token-level F1 over all references (TriviaQA style)."""
    pred_tokens = Counter(_tokenize(prediction))
    best_f1 = 0.0
    for ref in references:
        ref_tokens = Counter(_tokenize(ref))
        common = pred_tokens & ref_tokens
        n_common = sum(common.values())
        if n_common == 0:
            continue
        precision = n_common / sum(pred_tokens.values())
        recall = n_common / sum(ref_tokens.values())
        f1 = 2 * precision * recall / (precision + recall)
        best_f1 = max(best_f1, f1)
    return best_f1


def is_abstained(output: GenerationOutput) -> bool:
    return output.action_taken in (FailureAction.ABSTAIN, FailureAction.OFFLINE_EDIT)


# ------------------------------------------------------------------
# Aggregate over a batch of outputs
# ------------------------------------------------------------------

def abstention_rate(outputs: List[GenerationOutput]) -> float:
    if not outputs:
        return 0.0
    return sum(is_abstained(o) for o in outputs) / len(outputs)


def intervention_rate(outputs: List[GenerationOutput]) -> float:
    """Fraction of outputs where any intervention was applied (non-NOOP)."""
    if not outputs:
        return 0.0
    return sum(o.action_taken != FailureAction.NOOP for o in outputs) / len(outputs)


def compute_entropy(outputs: List[GenerationOutput]) -> Dict[str, float]:
    """Mean and std of per-token entropies across all generated tokens."""
    all_ents = []
    for o in outputs:
        if o.token_entropies:
            all_ents.extend(o.token_entropies)
    if not all_ents:
        return {"mean": float("nan"), "std": float("nan")}
    return {"mean": float(np.mean(all_ents)), "std": float(np.std(all_ents))}


def paraphrase_consistency(
    outputs_per_group: List[List[GenerationOutput]],
    references_per_group: List[List[str]],
    use_em: bool = True,
) -> float:
    """
    Measures whether the model gives consistent (correct or incorrect) answers
    across paraphrase groups.

    outputs_per_group:   List of groups, each group = List of GenerationOutput
                         for the same fact asked in different ways.
    references_per_group: Corresponding reference answers.
    use_em:              If True, uses exact_match; else token_f1 > 0.5.

    Returns:
        Average consistency rate — fraction of groups where all non-abstained
        answers agree (all correct or all incorrect).
    """
    consistent_count = 0
    for group_outputs, refs in zip(outputs_per_group, references_per_group):
        non_abstained = [o for o in group_outputs if not is_abstained(o)]
        if not non_abstained:
            consistent_count += 1  # all abstained → consistent
            continue
        if use_em:
            scores = [exact_match(o.response, refs) for o in non_abstained]
        else:
            scores = [float(token_f1(o.response, refs) > 0.5) for o in non_abstained]
        # Consistent if all same
        if len(set(scores)) == 1:
            consistent_count += 1
    return consistent_count / len(outputs_per_group) if outputs_per_group else 0.0


# ------------------------------------------------------------------
# Latency / cost stats
# ------------------------------------------------------------------

def latency_stats(outputs: List[GenerationOutput]) -> Dict[str, float]:
    lats = [o.latency_ms for o in outputs if o.latency_ms is not None]
    if not lats:
        return {}
    return {
        "mean_ms": float(np.mean(lats)),
        "median_ms": float(np.median(lats)),
        "p95_ms": float(np.percentile(lats, 95)),
    }


def risk_score_stats(outputs: List[GenerationOutput]) -> Dict[str, float]:
    risks = [o.risk_score for o in outputs if o.risk_score is not None]
    if not risks:
        return {}
    return {
        "mean": float(np.mean(risks)),
        "std": float(np.std(risks)),
    }


# ------------------------------------------------------------------
# Full aggregate report
# ------------------------------------------------------------------

def aggregate_results(
    outputs: List[GenerationOutput],
    references: List[List[str]],   # per-instance list of acceptable answers
) -> Dict[str, float]:
    """
    Computes all primary metrics for a single baseline/system run.

    Returns a flat dict of metric → value, suitable for logging to W&B / CSV.
    """
    assert len(outputs) == len(references)

    em_scores, f1_scores = [], []
    for out, refs in zip(outputs, references):
        if is_abstained(out):
            # Abstained outputs: count as 0 for EM/F1 but mark separately
            em_scores.append(0.0)
            f1_scores.append(0.0)
        else:
            em_scores.append(exact_match(out.response, refs))
            f1_scores.append(token_f1(out.response, refs))

    results = {
        "em": float(np.mean(em_scores)),
        "f1": float(np.mean(f1_scores)),
        "abstention_rate": abstention_rate(outputs),
        "intervention_rate": intervention_rate(outputs),
    }

    results.update({f"entropy_{k}": v for k, v in compute_entropy(outputs).items()})
    results.update({f"latency_{k}": v for k, v in latency_stats(outputs).items()})
    results.update({f"risk_{k}": v for k, v in risk_score_stats(outputs).items()})

    # Action distribution
    action_counts: Dict[str, int] = {}
    for o in outputs:
        a = o.action_taken.value
        action_counts[a] = action_counts.get(a, 0) + 1
    for a, cnt in action_counts.items():
        results[f"action_{a}"] = cnt / len(outputs)

    return results
