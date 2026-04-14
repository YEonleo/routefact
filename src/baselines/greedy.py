"""
Greedy / temperature-sampling decoder — the no-intervention baseline.
"""

from __future__ import annotations

import time
from typing import Optional

import torch

from ..models.model_wrapper import ModelWrapper
from .base import BaseGenerator, FailureAction, GenerationOutput


class GreedyDecoder(BaseGenerator):
    """
    Standard autoregressive generation with no hallucination mitigation.

    Args:
        wrapper:          Pre-loaded ModelWrapper.
        max_new_tokens:   Maximum tokens to generate.
        do_sample:        If True, use temperature sampling instead of greedy.
        temperature:      Sampling temperature (only used when do_sample=True).
        top_p:            Nucleus sampling probability.
    """

    def __init__(
        self,
        wrapper: ModelWrapper,
        max_new_tokens: int = 50,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_p: float = 0.9,
    ) -> None:
        self.wrapper = wrapper
        self.max_new_tokens = max_new_tokens
        self.do_sample = do_sample
        self.temperature = temperature
        self.top_p = top_p

    @torch.no_grad()
    def generate(self, prompt: str, **kwargs) -> GenerationOutput:
        t0 = time.perf_counter()

        enc = self.wrapper.encode(prompt)
        input_ids = enc["input_ids"].to(self.wrapper.device)
        attn_mask = enc["attention_mask"].to(self.wrapper.device)
        prompt_len = input_ids.shape[1]

        gen_kwargs = dict(
            max_new_tokens=self.max_new_tokens,
            do_sample=self.do_sample,
            temperature=self.temperature if self.do_sample else 1.0,
            top_p=self.top_p if self.do_sample else 1.0,
            pad_token_id=self.wrapper.tokenizer.pad_token_id,
            eos_token_id=self.wrapper.tokenizer.eos_token_id,
        )
        gen_kwargs.update(kwargs)

        output_ids, prompt_hidden = self.wrapper.generate_with_hidden_states(
            input_ids, attention_mask=attn_mask, **gen_kwargs
        )

        new_ids = output_ids[:, prompt_len:]
        response = self.wrapper.decode(new_ids)[0]

        # Compute per-token probabilities for the newly generated tokens.
        token_probs, token_entropies = self._compute_token_stats(
            input_ids, new_ids
        )

        latency_ms = (time.perf_counter() - t0) * 1000

        return GenerationOutput(
            prompt=prompt,
            response=response,
            action_taken=FailureAction.NOOP,
            token_ids=new_ids,
            token_probs=token_probs,
            token_entropies=token_entropies,
            prompt_hidden=prompt_hidden,
            latency_ms=latency_ms,
        )

    @torch.no_grad()
    def _compute_token_stats(
        self,
        prompt_ids: torch.Tensor,
        new_ids: torch.Tensor,
    ):
        """Re-runs a forward pass over the full sequence to get per-token logits."""
        if new_ids.shape[1] == 0:
            return [], []

        full_ids = torch.cat([prompt_ids, new_ids], dim=1)
        logits, _ = self.wrapper.get_logits(full_ids)

        probs_list, ent_list = [], []
        prompt_len = prompt_ids.shape[1]
        for step in range(new_ids.shape[1]):
            # logits at position (prompt_len - 1 + step) predict token at (prompt_len + step)
            step_logits = logits[0, prompt_len - 1 + step, :]
            step_probs = torch.softmax(step_logits, dim=-1)
            tok_id = new_ids[0, step].item()
            probs_list.append(step_probs[tok_id].item())
            # Shannon entropy in nats
            ent = -(step_probs * (step_probs + 1e-12).log()).sum().item()
            ent_list.append(ent)

        return probs_list, ent_list
