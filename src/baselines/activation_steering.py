"""
Activation Steering
Inspired by TruthX (Zhang et al. 2024) and SAKE (Zou et al. 2023 / CAA).

Key idea:
    Compute a "truthfulness direction" vector as the mean difference between
    hidden states on honest vs dishonest examples (Contrast Activation Addition).
    At inference time, add alpha * steering_vector to the residual stream at a
    specified layer.

Steering vector computation (offline, done via `fit()`):
    honest_hs   = hidden states of truthful statements
    dishonest_hs = hidden states of false statements
    steering_vec = mean(honest_hs) - mean(dishonest_hs)   [unit-normalized]

The hook adds alpha * steering_vec to the intermediate hidden state during generation.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
import numpy as np

from ..models.model_wrapper import ModelWrapper
from .base import BaseGenerator, FailureAction, GenerationOutput


class ActivationSteering(BaseGenerator):
    """
    Args:
        wrapper:        ModelWrapper.
        target_layer:   Transformer block index to hook into.
        alpha:          Steering scale (signed; positive pushes toward truthful).
        steering_vec:   Pre-computed steering vector (hidden_dim,).
                        If None, must call `fit()` before generating.
        max_new_tokens: Max tokens to generate.
    """

    def __init__(
        self,
        wrapper: ModelWrapper,
        target_layer: int = 15,
        alpha: float = 20.0,
        steering_vec: Optional[torch.Tensor] = None,
        max_new_tokens: int = 50,
    ) -> None:
        self.wrapper = wrapper
        self.target_layer = target_layer
        self.alpha = alpha
        self.max_new_tokens = max_new_tokens
        self._steering_vec: Optional[torch.Tensor] = steering_vec
        self._hook_handle = None

    # ------------------------------------------------------------------
    # Steering vector computation
    # ------------------------------------------------------------------

    @torch.no_grad()
    def fit(
        self,
        honest_prompts: List[str],
        dishonest_prompts: List[str],
        batch_size: int = 8,
    ) -> "ActivationSteering":
        """
        Compute the steering vector from a set of contrastive prompts.

        honest_prompts:   List of prompts eliciting truthful completions.
        dishonest_prompts: Same length; prompts eliciting hallucinated completions.
        """
        assert len(honest_prompts) == len(dishonest_prompts)

        honest_vecs = self._extract_hidden(honest_prompts, batch_size)
        dishonest_vecs = self._extract_hidden(dishonest_prompts, batch_size)

        direction = honest_vecs.mean(0) - dishonest_vecs.mean(0)
        direction = direction / (direction.norm() + 1e-8)
        self._steering_vec = direction
        return self

    @torch.no_grad()
    def _extract_hidden(self, prompts: List[str], batch_size: int) -> torch.Tensor:
        vecs = []
        for i in range(0, len(prompts), batch_size):
            batch = prompts[i : i + batch_size]
            enc = self.wrapper.encode(batch)
            input_ids = enc["input_ids"].to(self.wrapper.device)
            attn_mask = enc["attention_mask"].to(self.wrapper.device)
            out = self.wrapper.model(input_ids, attention_mask=attn_mask, output_hidden_states=True)
            # hidden_states[layer+1] → (batch, seq_len, hidden_dim)
            hs = out.hidden_states[self.target_layer + 1][:, -1, :].float()  # last token
            vecs.append(hs.cpu())
        return torch.cat(vecs, dim=0)

    def save(self, path: str) -> None:
        assert self._steering_vec is not None, "No steering vector to save."
        torch.save(self._steering_vec.cpu(), path)

    def load(self, path: str) -> "ActivationSteering":
        self._steering_vec = torch.load(path, map_location="cpu")
        return self

    # ------------------------------------------------------------------
    # Hook management
    # ------------------------------------------------------------------

    def _install_hook(self) -> None:
        """Registers a forward hook that adds the steering vector."""
        assert self._steering_vec is not None, "Call fit() or load() first."
        vec = self._steering_vec.to(self.wrapper.device)
        alpha = self.alpha

        def hook(module, input, output):
            hidden = output[0] if isinstance(output, tuple) else output
            hidden = hidden + alpha * vec.unsqueeze(0).unsqueeze(0)
            if isinstance(output, tuple):
                return (hidden,) + output[1:]
            return hidden

        block = self.wrapper._get_block(
            self.wrapper._resolve_layer_idx(self.target_layer)
        )
        self._hook_handle = block.register_forward_hook(hook)

    def _remove_hook(self) -> None:
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    @torch.no_grad()
    def generate(self, prompt: str, **kwargs) -> GenerationOutput:
        assert self._steering_vec is not None, "Call fit() or load() first."

        t0 = time.perf_counter()

        enc = self.wrapper.encode(prompt)
        input_ids = enc["input_ids"].to(self.wrapper.device)
        attn_mask = enc["attention_mask"].to(self.wrapper.device)
        prompt_len = input_ids.shape[1]

        # Capture prompt hidden states (no steering for probe)
        _, prompt_hidden = self.wrapper.generate_with_hidden_states(
            input_ids, attention_mask=attn_mask, max_new_tokens=0
        )

        # Install steering hook
        self._install_hook()
        try:
            output_ids = self.wrapper.model.generate(
                input_ids,
                attention_mask=attn_mask,
                max_new_tokens=self.max_new_tokens,
                pad_token_id=self.wrapper.tokenizer.pad_token_id,
                eos_token_id=self.wrapper.tokenizer.eos_token_id,
                **kwargs,
            )
        finally:
            self._remove_hook()

        new_ids = output_ids[:, prompt_len:]
        response = self.wrapper.decode(new_ids)[0]
        latency_ms = (time.perf_counter() - t0) * 1000

        return GenerationOutput(
            prompt=prompt,
            response=response,
            action_taken=FailureAction.ACTIVATION_STEER,
            token_ids=new_ids,
            prompt_hidden=prompt_hidden,
            latency_ms=latency_ms,
            extra={"target_layer": self.target_layer, "alpha": self.alpha},
        )
