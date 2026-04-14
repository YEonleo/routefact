"""
Shared base types for all generation strategies.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional

import torch


class FailureAction(str, Enum):
    NOOP = "noop"
    MONITORING_DECODE = "monitoring_decode"
    ACTIVATION_STEER = "activation_steer"
    ABSTAIN = "abstain"
    OFFLINE_EDIT = "offline_edit"


@dataclass
class GenerationOutput:
    """Unified output object returned by every generator."""

    prompt: str
    response: str
    action_taken: FailureAction = FailureAction.NOOP

    # optional diagnostics
    token_ids: Optional[torch.Tensor] = None
    token_probs: Optional[List[float]] = None          # per-generated token
    token_entropies: Optional[List[float]] = None
    prompt_hidden: Optional[Dict[str, torch.Tensor]] = None
    risk_score: Optional[float] = None
    latency_ms: Optional[float] = None
    extra: Dict = field(default_factory=dict)


class BaseGenerator(ABC):
    """
    Abstract base for all generators / baselines.

    Subclasses must implement `generate`.  `batch_generate` defaults to
    a sequential loop but can be overridden for true batching.
    """

    @abstractmethod
    def generate(self, prompt: str, **kwargs) -> GenerationOutput:
        ...

    def batch_generate(
        self, prompts: List[str], **kwargs
    ) -> List[GenerationOutput]:
        return [self.generate(p, **kwargs) for p in prompts]

    @property
    def name(self) -> str:
        return self.__class__.__name__
