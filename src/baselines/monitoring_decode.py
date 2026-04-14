"""
Monitoring Decoder
Inspired by HALLUCANA / DSVD / ActLCD paradigm:
  - Generate tokens step by step.
  - Monitor per-token entropy.
  - If entropy spikes above threshold, roll back the last N tokens and
    regenerate with a fallback strategy (contrastive decoding step or
    simply re-sampling with lower temperature).

This is a simplified, self-contained version that does NOT require a
separate reference model.  It is suitable as a representative baseline
for the "monitoring decoding" family.
"""

from __future__ import annotations

import time
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F

from ..models.model_wrapper import ModelWrapper
from .base import BaseGenerator, FailureAction, GenerationOutput


class MonitoringDecoder(BaseGenerator):
    """
    Args:
        wrapper:            ModelWrapper.
        entropy_threshold:  Nats; if per-token entropy exceeds this, trigger alert.
        window_size:        Rolling window of tokens to monitor.
        rollback_n:         How many tokens to roll back on alert.
        fallback_temp:      Temperature for the fallback re-generation step.
        max_new_tokens:     Maximum tokens to generate.
        max_alerts:         Maximum times the alert can fire (avoids infinite loops).
    """

    def __init__(
        self,
        wrapper: ModelWrapper,
        entropy_threshold: float = 2.0,
        window_size: int = 5,
        rollback_n: int = 3,
        fallback_temp: float = 0.3,
        max_new_tokens: int = 50,
        max_alerts: int = 3,
    ) -> None:
        self.wrapper = wrapper
        self.entropy_threshold = entropy_threshold
        self.window_size = window_size
        self.rollback_n = rollback_n
        self.fallback_temp = fallback_temp
        self.max_new_tokens = max_new_tokens
        self.max_alerts = max_alerts

    def _token_entropy(self, logits: torch.Tensor) -> float:
        """Shannon entropy (nats) of a single token distribution."""
        p = F.softmax(logits, dim=-1)
        return -(p * (p + 1e-12).log()).sum().item()

    @torch.no_grad()
    def generate(self, prompt: str, **kwargs) -> GenerationOutput:
        t0 = time.perf_counter()

        enc = self.wrapper.encode(prompt)
        input_ids = enc["input_ids"].to(self.wrapper.device)
        attn_mask = enc["attention_mask"].to(self.wrapper.device)
        prompt_len = input_ids.shape[1]

        # Capture prompt hidden states
        _, prompt_hidden = self.wrapper.generate_with_hidden_states(
            input_ids, attention_mask=attn_mask, max_new_tokens=0
        )

        generated_ids: List[int] = []
        entropies: List[float] = []
        token_probs: List[float] = []
        n_alerts = 0

        current_ids = input_ids.clone()

        for step in range(self.max_new_tokens):
            # Forward pass for next token distribution
            logits, _ = self.wrapper.get_logits(current_ids)
            next_logits = logits[0, -1, :]  # (vocab,)

            ent = self._token_entropy(next_logits)

            # Alert condition: sustained high entropy over the window
            recent_ents = entropies[-self.window_size :]
            sustained = (
                len(recent_ents) >= self.window_size
                and sum(recent_ents) / len(recent_ents) > self.entropy_threshold
            )
            single_spike = ent > self.entropy_threshold * 1.5  # hard spike

            if (sustained or single_spike) and n_alerts < self.max_alerts:
                n_alerts += 1
                # Roll back
                rollback = min(self.rollback_n, len(generated_ids))
                if rollback > 0:
                    generated_ids = generated_ids[:-rollback]
                    entropies = entropies[:-rollback]
                    token_probs = token_probs[:-rollback]
                    current_ids = torch.cat(
                        [input_ids, torch.tensor([generated_ids], device=self.wrapper.device)],
                        dim=1,
                    ) if generated_ids else input_ids.clone()

                # Fallback: greedy from lower-temperature logits
                fallback_logits = next_logits / self.fallback_temp
                next_token_id = fallback_logits.argmax().item()
            else:
                # Normal greedy
                next_token_id = next_logits.argmax().item()

            probs = F.softmax(next_logits, dim=-1)
            token_probs.append(probs[next_token_id].item())
            entropies.append(ent)
            generated_ids.append(next_token_id)

            # Append to context
            next_tensor = torch.tensor([[next_token_id]], device=self.wrapper.device)
            current_ids = torch.cat([current_ids, next_tensor], dim=1)

            # EOS check
            if next_token_id == self.wrapper.tokenizer.eos_token_id:
                break

        new_ids = torch.tensor([generated_ids], device=self.wrapper.device)
        response = self.wrapper.decode(new_ids)[0]
        latency_ms = (time.perf_counter() - t0) * 1000

        return GenerationOutput(
            prompt=prompt,
            response=response,
            action_taken=FailureAction.MONITORING_DECODE,
            token_ids=new_ids,
            token_probs=token_probs,
            token_entropies=entropies,
            prompt_hidden=prompt_hidden,
            latency_ms=latency_ms,
            extra={
                "n_alerts": n_alerts,
                "entropy_threshold": self.entropy_threshold,
            },
        )
