"""
RouteFact — Failure-Type-Aware Routing Controller

Decision loop:
    1. Run HallucinationProbe on the prompt → (risk_score, entropy)
    2. Classify failure type using the rule-based classifier.
    3. Compute cost-aware action:
           a* = argmax_a  E[Gain(a|z)] - λ·Cost(a)
    4. Dispatch to the appropriate generator.

Supported actions:
    noop             → GreedyDecoder
    monitoring_decode→ MonitoringDecoder
    activation_steer → ActivationSteering
    abstain          → return empty response + flag
    offline_edit     → return empty response + flag for edit queue

Action set can be restricted at init time (e.g. to ablate individual arms).
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional

import torch

from ..baselines.base import BaseGenerator, FailureAction, GenerationOutput
from ..baselines.greedy import GreedyDecoder
from ..baselines.monitoring_decode import MonitoringDecoder
from ..baselines.activation_steering import ActivationSteering
from .failure_types import (
    FailureType,
    classify_failure_type,
    select_action,
    COST_TABLE,
)
from .probe import HallucinationProbe


_ACTION_TO_FAILURE_ACTION = {
    "noop": FailureAction.NOOP,
    "monitoring_decode": FailureAction.MONITORING_DECODE,
    "activation_steer": FailureAction.ACTIVATION_STEER,
    "abstain": FailureAction.ABSTAIN,
    "offline_edit": FailureAction.OFFLINE_EDIT,
}


class RouteFact(BaseGenerator):
    """
    Args:
        probe:                  Fitted HallucinationProbe.
        greedy:                 GreedyDecoder (no-op arm).
        monitoring:             MonitoringDecoder arm.
        steering:               ActivationSteering arm.
        lambda_cost:            Cost penalty weight λ.
        risk_threshold_low:     Below → force LOW_RISK.
        risk_threshold_high:    Above → force KNOWLEDGE_ABSENT.
        expression_entropy_max: Entropy limit for EXPRESSION_FAILURE.
        available_actions:      Restrict the action set for ablation.
        paraphrase_cache:       External dict mapping prompt → List[bool]
                                (True=failed) for consistency tracking.
    """

    def __init__(
        self,
        probe: HallucinationProbe,
        greedy: GreedyDecoder,
        monitoring: MonitoringDecoder,
        steering: Optional[ActivationSteering] = None,
        lambda_cost: float = 0.3,
        risk_threshold_low: float = 0.25,
        risk_threshold_high: float = 0.65,
        expression_entropy_max: float = 1.5,
        available_actions: Optional[List[str]] = None,
        paraphrase_cache: Optional[Dict[str, List[bool]]] = None,
    ) -> None:
        self.probe = probe
        self.greedy = greedy
        self.monitoring = monitoring
        self.steering = steering
        self.lambda_cost = lambda_cost
        self.risk_threshold_low = risk_threshold_low
        self.risk_threshold_high = risk_threshold_high
        self.expression_entropy_max = expression_entropy_max
        self.paraphrase_cache = paraphrase_cache or {}

        # Default to all actions; drop activation_steer if no steering model
        if available_actions is not None:
            self.available_actions = available_actions
        else:
            self.available_actions = list(COST_TABLE.keys())
            if steering is None and "activation_steer" in self.available_actions:
                self.available_actions.remove("activation_steer")

        # Routing statistics for reporting
        self._routing_stats: Dict[str, int] = {a: 0 for a in self.available_actions}
        self._failure_type_stats: Dict[str, int] = {ft.value: 0 for ft in FailureType}

    # ------------------------------------------------------------------
    # Core routing logic
    # ------------------------------------------------------------------

    def route(
        self, prompt: str, paraphrase_key: Optional[str] = None
    ) -> tuple[str, FailureType, float, float]:
        """
        Returns (action_name, failure_type, risk_score, entropy).

        paraphrase_key: If provided, looks up the paraphrase consistency cache
                        to detect stable knowledge absence.
        """
        risk_score, entropy = self.probe.score(prompt)

        # Paraphrase consistency: did this fact fail repeatedly?
        key = paraphrase_key or prompt
        past_failures = self.paraphrase_cache.get(key, [])
        consistent_failure = (
            len(past_failures) >= 3 and sum(past_failures) / len(past_failures) >= 0.8
        )

        failure_type = classify_failure_type(
            risk_score=risk_score,
            entropy=entropy,
            consistent_failure=consistent_failure,
            risk_threshold_low=self.risk_threshold_low,
            risk_threshold_high=self.risk_threshold_high,
            expression_entropy_max=self.expression_entropy_max,
        )

        action = select_action(
            failure_type,
            lambda_cost=self.lambda_cost,
            available_actions=self.available_actions,
        )

        return action, failure_type, risk_score, entropy

    def register_outcome(self, paraphrase_key: str, was_wrong: bool) -> None:
        """Update the paraphrase consistency cache with a generation outcome."""
        if paraphrase_key not in self.paraphrase_cache:
            self.paraphrase_cache[paraphrase_key] = []
        self.paraphrase_cache[paraphrase_key].append(was_wrong)

    # ------------------------------------------------------------------
    # Generate
    # ------------------------------------------------------------------

    def generate(
        self,
        prompt: str,
        paraphrase_key: Optional[str] = None,
        **kwargs,
    ) -> GenerationOutput:
        t0 = time.perf_counter()

        action, failure_type, risk_score, entropy = self.route(prompt, paraphrase_key)

        # Update stats
        self._routing_stats[action] = self._routing_stats.get(action, 0) + 1
        self._failure_type_stats[failure_type.value] = (
            self._failure_type_stats.get(failure_type.value, 0) + 1
        )

        # Dispatch
        if action == "noop":
            out = self.greedy.generate(prompt, **kwargs)

        elif action == "monitoring_decode":
            out = self.monitoring.generate(prompt, **kwargs)

        elif action == "activation_steer":
            assert self.steering is not None
            out = self.steering.generate(prompt, **kwargs)

        elif action in ("abstain", "offline_edit"):
            out = GenerationOutput(
                prompt=prompt,
                response="",
                action_taken=_ACTION_TO_FAILURE_ACTION[action],
                risk_score=risk_score,
            )
        else:
            out = self.greedy.generate(prompt, **kwargs)

        # Annotate the output
        out.action_taken = _ACTION_TO_FAILURE_ACTION[action]
        out.risk_score = risk_score
        if out.extra is None:
            out.extra = {}
        out.extra.update(
            {
                "failure_type": failure_type.value,
                "entropy": entropy,
                "action": action,
            }
        )
        if out.latency_ms is not None:
            routing_overhead_ms = (time.perf_counter() - t0) * 1000 - out.latency_ms
            out.extra["routing_overhead_ms"] = max(routing_overhead_ms, 0.0)

        return out

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def routing_report(self) -> Dict:
        total = sum(self._routing_stats.values())
        return {
            "total": total,
            "action_counts": dict(self._routing_stats),
            "action_rates": {
                k: v / max(total, 1) for k, v in self._routing_stats.items()
            },
            "failure_type_counts": dict(self._failure_type_stats),
        }
