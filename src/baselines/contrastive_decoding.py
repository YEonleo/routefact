"""
Contrastive Decoding (CD)
Li et al. 2022 — "Contrastive Decoding: Open-ended Text Generation as Optimization"

Key idea:
    logits_CD = logits_expert - alpha * logits_amateur
subject to the adaptive plausibility constraint:
    only tokens where p_expert(x) >= beta * max(p_expert) are retained.

The "amateur" is typically a weaker model (smaller, fewer layers).
If no separate amateur model is available, we approximate it by using
the same model with dropout enabled (training-mode forward).
"""

from __future__ import annotations

import time
from typing import Optional

import torch
import torch.nn.functional as F

from ..models.model_wrapper import ModelWrapper
from .base import BaseGenerator, FailureAction, GenerationOutput


class ContrastiveDecoder(BaseGenerator):
    """
    Args:
        expert:       ModelWrapper for the strong (expert) model.
        amateur:      Optional ModelWrapper for the weak (amateur) model.
                      If None, the expert model is reused with dropout.
        alpha:        Weight on the amateur term.
        beta:         Plausibility filter: keep tokens where
                      p_expert >= beta * max(p_expert).
        max_new_tokens: Maximum tokens to generate.
    """

    def __init__(
        self,
        expert: ModelWrapper,
        amateur: Optional[ModelWrapper] = None,
        alpha: float = 0.1,
        beta: float = 0.5,
        max_new_tokens: int = 50,
    ) -> None:
        self.expert = expert
        self.amateur = amateur  # None → use dropout approximation
        self.alpha = alpha
        self.beta = beta
        self.max_new_tokens = max_new_tokens

    # ------------------------------------------------------------------
    # Logit processor compatible with HF generate()
    # ------------------------------------------------------------------

    def _make_logits_processor(self, input_length: int):
        """Returns a HuggingFace LogitsProcessor that applies CD."""
        from transformers import LogitsProcessor

        expert_model = self.expert.model
        amateur_model = self.amateur.model if self.amateur else None
        alpha = self.alpha
        beta = self.beta

        class CDLogitsProcessor(LogitsProcessor):
            def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
                # scores: (batch, vocab_size) — expert logits at current step

                # Amateur logits
                if amateur_model is not None:
                    with torch.no_grad():
                        am_out = amateur_model(input_ids)
                    am_logits = am_out.logits[:, -1, :]
                else:
                    # Dropout approximation: enable dropout temporarily
                    expert_model.train()
                    with torch.no_grad():
                        am_out = expert_model(input_ids)
                    am_logits = am_out.logits[:, -1, :]
                    expert_model.eval()

                # Plausibility mask
                p_expert = F.softmax(scores, dim=-1)
                threshold = beta * p_expert.max(dim=-1, keepdim=True).values
                mask = p_expert < threshold  # True → suppress

                # CD score
                cd_scores = scores - alpha * am_logits
                cd_scores[mask] = -float("inf")
                return cd_scores

        return CDLogitsProcessor()

    @torch.no_grad()
    def generate(self, prompt: str, **kwargs) -> GenerationOutput:
        t0 = time.perf_counter()

        enc = self.expert.encode(prompt)
        input_ids = enc["input_ids"].to(self.expert.device)
        attn_mask = enc["attention_mask"].to(self.expert.device)
        prompt_len = input_ids.shape[1]

        # Grab prompt hidden states
        _, prompt_hidden = self.expert.generate_with_hidden_states(
            input_ids,
            attention_mask=attn_mask,
            max_new_tokens=0,  # dummy — just need hidden states
        )

        logits_processor = self._make_logits_processor(prompt_len)

        from transformers import LogitsProcessorList

        output_ids = self.expert.model.generate(
            input_ids,
            attention_mask=attn_mask,
            max_new_tokens=self.max_new_tokens,
            logits_processor=LogitsProcessorList([logits_processor]),
            pad_token_id=self.expert.tokenizer.pad_token_id,
            eos_token_id=self.expert.tokenizer.eos_token_id,
            **kwargs,
        )

        new_ids = output_ids[:, prompt_len:]
        response = self.expert.decode(new_ids)[0]
        latency_ms = (time.perf_counter() - t0) * 1000

        return GenerationOutput(
            prompt=prompt,
            response=response,
            action_taken=FailureAction.MONITORING_DECODE,  # CD is a decode-level intervention
            token_ids=new_ids,
            prompt_hidden=prompt_hidden,
            latency_ms=latency_ms,
            extra={"alpha": self.alpha, "beta": self.beta},
        )
