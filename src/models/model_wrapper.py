"""
ModelWrapper: loads a HuggingFace causal-LM and registers forward hooks for
extracting hidden states / logits at arbitrary layers.
"""

from __future__ import annotations

import contextlib
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig


class HiddenStateCache:
    """Accumulates hidden states captured by forward hooks."""

    def __init__(self) -> None:
        self._states: Dict[str, torch.Tensor] = {}

    def store(self, key: str, tensor: torch.Tensor) -> None:
        self._states[key] = tensor.detach()

    def get(self, key: str) -> Optional[torch.Tensor]:
        return self._states.get(key)

    def clear(self) -> None:
        self._states.clear()

    @property
    def keys(self) -> List[str]:
        return list(self._states.keys())


class ModelWrapper:
    """
    Wraps a HuggingFace AutoModelForCausalLM.

    Provides:
        - `generate_with_hidden_states`: runs generation and returns token ids
          together with hidden-state snapshots at the specified layers.
        - `get_logits`: forward pass returning (logits, hidden_states).
        - Hook-based hidden-state extraction without modifying model internals.

    Args:
        model_name:   HuggingFace model id or local path.
        dtype:        "float16", "bfloat16", or "float32".
        device_map:   Passed to `from_pretrained` (e.g. "auto").
        layers:       List of layer indices to capture.  Negative indices work
                      (e.g. -1 = last transformer block).
    """

    def __init__(
        self,
        model_name: str,
        dtype: str = "float16",
        device_map: str = "auto",
        layers: Optional[List[int]] = None,
    ) -> None:
        self.model_name = model_name
        self.layers = layers or [-1, -4, -8]

        torch_dtype = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }[dtype]

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, use_fast=True, padding_side="left"
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=torch_dtype,          # transformers >= 4.45: use `dtype` not `torch_dtype`
            device_map=device_map,
            output_hidden_states=True,
        )
        self.model.eval()

        self.cache = HiddenStateCache()
        self._hooks: List[torch.utils.hooks.RemovableHook] = []
        self._num_layers: int = self._count_layers()
        self._register_hooks()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _count_layers(self) -> int:
        """Detects how many transformer blocks the model has."""
        # Works for LLaMA / Mistral / GPT-2 style models.
        if hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            return len(self.model.model.layers)
        if hasattr(self.model, "transformer") and hasattr(
            self.model.transformer, "h"
        ):
            return len(self.model.transformer.h)
        raise RuntimeError(
            "Cannot auto-detect number of layers; override `_count_layers`."
        )

    def _resolve_layer_idx(self, idx: int) -> int:
        if idx < 0:
            return self._num_layers + idx
        return idx

    def _make_hook(self, layer_key: str):
        def hook(module: nn.Module, input, output):
            # output is typically a tuple; first element is the hidden state
            hidden = output[0] if isinstance(output, tuple) else output
            self.cache.store(layer_key, hidden[:, -1, :].float())  # last token

        return hook

    def _register_hooks(self) -> None:
        self._remove_hooks()
        for raw_idx in self.layers:
            idx = self._resolve_layer_idx(raw_idx)
            layer_key = f"layer_{idx}"
            block = self._get_block(idx)
            h = block.register_forward_hook(self._make_hook(layer_key))
            self._hooks.append(h)

    def _remove_hooks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def _get_block(self, idx: int) -> nn.Module:
        if hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            return self.model.model.layers[idx]
        if hasattr(self.model, "transformer") and hasattr(
            self.model.transformer, "h"
        ):
            return self.model.transformer.h[idx]
        raise RuntimeError("Cannot locate transformer block.")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @torch.no_grad()
    def get_logits(
        self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Single forward pass.

        Returns:
            logits:         (batch, seq_len, vocab_size)
            hidden_states:  dict mapping layer_key → (batch, hidden_dim)
        """
        self.cache.clear()
        outputs = self.model(input_ids, attention_mask=attention_mask)
        return outputs.logits, dict(self.cache._states)

    @torch.no_grad()
    def generate_with_hidden_states(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        max_new_tokens: int = 50,
        **generation_kwargs,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Autoregressive generation.  Hidden states are captured from the
        *prompt* forward pass (before generation starts).

        Returns:
            output_ids:     (batch, seq_len + new_tokens)
            prompt_hidden:  dict mapping layer_key → (batch, hidden_dim)
        """
        self.cache.clear()
        # Forward pass on the prompt to grab hidden states.
        _ = self.model(input_ids, attention_mask=attention_mask)
        prompt_hidden = {k: v.clone() for k, v in self.cache._states.items()}

        # max_new_tokens=0 means caller only wanted hidden states, skip generation.
        if max_new_tokens == 0:
            return input_ids, prompt_hidden

        output_ids = self.model.generate(
            input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            **generation_kwargs,
        )
        return output_ids, prompt_hidden

    def encode(
        self,
        text: str | List[str],
        return_tensors: str = "pt",
        padding: bool = True,
        truncation: bool = True,
        max_length: int = 512,
    ) -> Dict[str, torch.Tensor]:
        return self.tokenizer(
            text,
            return_tensors=return_tensors,
            padding=padding,
            truncation=truncation,
            max_length=max_length,
        )

    def decode(self, token_ids: torch.Tensor, skip_special_tokens: bool = True) -> List[str]:
        if token_ids.dim() == 1:
            token_ids = token_ids.unsqueeze(0)
        return self.tokenizer.batch_decode(token_ids, skip_special_tokens=skip_special_tokens)

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def __del__(self):
        self._remove_hooks()
