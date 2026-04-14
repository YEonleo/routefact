"""
DoLa — Decoding by Contrasting Layers
Chuang et al. 2023 — "DoLa: Decoding by Contrasting Layers Improves Factuality in LLMs"

Key idea:
    At each decoding step, select a "premature" (earlier) layer by finding the
    one whose output distribution has the HIGHEST Jensen-Shannon Divergence from
    the final layer.  Then contrast the final-layer logits with the premature layer:

        log p_DoLa(x) ∝ log p_final(x) - log p_premature(x)

    A relative-top filter removes tokens that are extremely unlikely under the
    final layer before applying the contrastive term.
"""

from __future__ import annotations

import time
from typing import List, Optional

import torch
import torch.nn.functional as F

from ..models.model_wrapper import ModelWrapper
from .base import BaseGenerator, FailureAction, GenerationOutput


def jensen_shannon_divergence(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """JSD between two probability distributions (batch-safe)."""
    m = 0.5 * (p + q)
    kl_pm = (p * (p / (m + 1e-12)).log()).sum(dim=-1)
    kl_qm = (q * (q / (m + 1e-12)).log()).sum(dim=-1)
    return 0.5 * kl_pm + 0.5 * kl_qm


class DoLaDecoder(BaseGenerator):
    """
    Args:
        wrapper:                  ModelWrapper (model must return all hidden states).
        candidate_premature_layers: Layer indices to consider as "premature".
        relative_top:             Relative-top filtering threshold.
        repetition_penalty:       Standard repetition penalty.
        max_new_tokens:           Max tokens to generate.
    """

    def __init__(
        self,
        wrapper: ModelWrapper,
        candidate_premature_layers: Optional[List[int]] = None,
        relative_top: float = 0.1,
        repetition_penalty: float = 1.2,
        max_new_tokens: int = 50,
    ) -> None:
        self.wrapper = wrapper
        self.candidate_premature_layers = candidate_premature_layers or list(
            range(0, wrapper._num_layers // 2, 2)
        )
        self.relative_top = relative_top
        self.repetition_penalty = repetition_penalty
        self.max_new_tokens = max_new_tokens

    def _get_layer_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Returns logits from every transformer block.
        Shape: (num_layers+1, batch, vocab_size)  — index 0 is embedding output.
        """
        with torch.no_grad():
            out = self.wrapper.model(
                input_ids, output_hidden_states=True
            )
        # out.hidden_states: tuple of (batch, seq_len, hidden_dim), length = num_layers+1
        lm_head = self.wrapper.model.lm_head
        norm = getattr(self.wrapper.model.model, "norm", None)

        all_logits = []
        for hs in out.hidden_states[1:]:  # skip embedding layer
            last_hs = hs[:, -1, :]  # (batch, hidden_dim)
            if norm is not None:
                last_hs = norm(last_hs)
            all_logits.append(lm_head(last_hs))  # (batch, vocab)

        return torch.stack(all_logits, dim=0)  # (L, batch, vocab)

    def _make_logits_processor(self, input_len: int):
        from transformers import LogitsProcessor

        wrapper = self.wrapper
        candidates = self.candidate_premature_layers
        rel_top = self.relative_top

        class DoLaLogitsProcessor(LogitsProcessor):
            def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
                # scores: final-layer logits (batch, vocab)
                all_layer_logits = []
                with torch.no_grad():
                    out = wrapper.model(input_ids, output_hidden_states=True)
                lm_head = wrapper.model.lm_head
                norm = getattr(wrapper.model.model, "norm", None)

                p_final = F.softmax(scores, dim=-1)

                # Compute each candidate layer's distribution and pick highest JSD
                best_logits = None
                best_jsd = -1.0
                for layer_idx in candidates:
                    hs = out.hidden_states[layer_idx + 1][:, -1, :]
                    if norm is not None:
                        hs = norm(hs)
                    l_logits = lm_head(hs)
                    p_layer = F.softmax(l_logits, dim=-1)
                    jsd = jensen_shannon_divergence(p_final, p_layer).mean().item()
                    if jsd > best_jsd:
                        best_jsd = jsd
                        best_logits = l_logits

                if best_logits is None:
                    return scores

                # Relative-top filter on final-layer logits
                max_prob = p_final.max(dim=-1, keepdim=True).values
                mask = p_final < rel_top * max_prob
                scores_filtered = scores.clone()
                scores_filtered[mask] = -float("inf")

                # Contrastive step
                dola_scores = scores_filtered - best_logits
                dola_scores[mask] = -float("inf")
                return dola_scores

        return DoLaLogitsProcessor()

    @torch.no_grad()
    def generate(self, prompt: str, **kwargs) -> GenerationOutput:
        t0 = time.perf_counter()

        enc = self.wrapper.encode(prompt)
        input_ids = enc["input_ids"].to(self.wrapper.device)
        attn_mask = enc["attention_mask"].to(self.wrapper.device)
        prompt_len = input_ids.shape[1]

        _, prompt_hidden = self.wrapper.generate_with_hidden_states(
            input_ids, attention_mask=attn_mask, max_new_tokens=0
        )

        from transformers import LogitsProcessorList, RepetitionPenaltyLogitsProcessor

        processors = LogitsProcessorList(
            [
                RepetitionPenaltyLogitsProcessor(self.repetition_penalty),
                self._make_logits_processor(prompt_len),
            ]
        )

        output_ids = self.wrapper.model.generate(
            input_ids,
            attention_mask=attn_mask,
            max_new_tokens=self.max_new_tokens,
            logits_processor=processors,
            pad_token_id=self.wrapper.tokenizer.pad_token_id,
            eos_token_id=self.wrapper.tokenizer.eos_token_id,
            **kwargs,
        )

        new_ids = output_ids[:, prompt_len:]
        response = self.wrapper.decode(new_ids)[0]
        latency_ms = (time.perf_counter() - t0) * 1000

        return GenerationOutput(
            prompt=prompt,
            response=response,
            action_taken=FailureAction.MONITORING_DECODE,
            token_ids=new_ids,
            prompt_hidden=prompt_hidden,
            latency_ms=latency_ms,
            extra={
                "candidate_premature_layers": self.candidate_premature_layers,
                "relative_top": self.relative_top,
            },
        )
