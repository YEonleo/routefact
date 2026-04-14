"""
Failure type taxonomy and cost model for RouteFact.

FailureType is derived from a combination of:
  - risk_score:    probability of hallucination (0–1) from the hidden-state probe
  - entropy:       average next-token entropy at the prompt boundary
  - consistency:   optional; set True if the model consistently fails across
                   paraphrases (signals stable knowledge absence rather than
                   transient expression failure)

Routing decision:
                   risk low    risk mid            risk high (consistent)
  entropy low:     NOOP        EXPRESSION_FAILURE  KNOWLEDGE_ABSENT
  entropy high:    NOOP        UNCERTAIN           KNOWLEDGE_ABSENT

Action selection (argmax expected_gain - lambda * cost):
  NOOP             → GreedyDecoder
  EXPRESSION_FAILURE → ActivationSteering
  UNCERTAIN        → MonitoringDecoder
  KNOWLEDGE_ABSENT → Abstain  (+ flag for offline edit)
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional


class FailureType(str, Enum):
    LOW_RISK = "low_risk"
    EXPRESSION_FAILURE = "expression_failure"   # knows it, mis-generates
    UNCERTAIN = "uncertain"                      # borderline; monitor
    KNOWLEDGE_ABSENT = "knowledge_absent"        # persistently wrong / unknown


@dataclass
class ActionCost:
    """Expected gain and cost of each action under a given failure type."""
    failure_type: FailureType
    risk_score: float
    entropy: float
    consistent_failure: bool = False


# Pre-defined cost table (can be overridden in config)
COST_TABLE: Dict[str, float] = {
    "noop": 0.0,
    "monitoring_decode": 1.5,
    "activation_steer": 2.0,
    "abstain": 0.5,
    "offline_edit": 3.0,
}

# Estimated effectiveness of each action per failure type (gain = prob_correct_if_used)
GAIN_TABLE: Dict[FailureType, Dict[str, float]] = {
    FailureType.LOW_RISK: {
        "noop": 0.95,
        "monitoring_decode": 0.93,
        "activation_steer": 0.90,
        "abstain": 0.0,
        "offline_edit": 0.0,
    },
    FailureType.EXPRESSION_FAILURE: {
        "noop": 0.30,
        "monitoring_decode": 0.55,
        "activation_steer": 0.75,
        "abstain": 0.0,
        "offline_edit": 0.60,
    },
    FailureType.UNCERTAIN: {
        "noop": 0.45,
        "monitoring_decode": 0.70,
        "activation_steer": 0.55,
        "abstain": 0.60,
        "offline_edit": 0.65,
    },
    FailureType.KNOWLEDGE_ABSENT: {
        "noop": 0.10,
        "monitoring_decode": 0.20,
        "activation_steer": 0.25,
        "abstain": 0.80,
        "offline_edit": 0.85,
    },
}


def classify_failure_type(
    risk_score: float,
    entropy: float,
    consistent_failure: bool = False,
    risk_threshold_low: float = 0.25,
    risk_threshold_high: float = 0.65,
    expression_entropy_max: float = 1.5,
) -> FailureType:
    """
    Rule-based failure type classifier.

    Args:
        risk_score:             Probe output ∈ [0,1].
        entropy:                Average per-token entropy at prompt boundary (nats).
        consistent_failure:     True if the model fails consistently across paraphrases.
        risk_threshold_low:     Below → LOW_RISK.
        risk_threshold_high:    Above → KNOWLEDGE_ABSENT (if consistent) or UNCERTAIN.
        expression_entropy_max: Above → not an expression failure.
    """
    if risk_score < risk_threshold_low:
        return FailureType.LOW_RISK

    if consistent_failure or risk_score >= risk_threshold_high:
        return FailureType.KNOWLEDGE_ABSENT

    # Mid-risk range
    if entropy <= expression_entropy_max:
        return FailureType.EXPRESSION_FAILURE
    else:
        return FailureType.UNCERTAIN


def select_action(
    failure_type: FailureType,
    lambda_cost: float = 0.3,
    available_actions: Optional[list] = None,
) -> str:
    """
    Cost-aware action selection:
        a* = argmax_a { E[Gain(a | z)] - lambda * Cost(a) }

    Returns the name of the selected action.
    """
    if available_actions is None:
        available_actions = list(COST_TABLE.keys())

    gains = GAIN_TABLE[failure_type]
    best_action = "noop"
    best_score = -float("inf")

    for action in available_actions:
        score = gains.get(action, 0.0) - lambda_cost * COST_TABLE.get(action, 0.0)
        if score > best_score:
            best_score = score
            best_action = action

    return best_action
