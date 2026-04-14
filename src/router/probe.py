"""
HallucinationProbe
Lightweight linear classifier trained on hidden states of the last-token
position to predict hallucination risk.

Training data format:
    X: (N, D) — concatenated hidden states from K specified layers.
    y: (N,)   — binary labels: 1 = hallucinated, 0 = factual.

Inference output:
    risk_score ∈ [0, 1]  — probability that the generation will be hallucinated.
    entropy              — mean entropy of next-token distribution at prompt end.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from ..models.model_wrapper import ModelWrapper


class HallucinationProbe:
    """
    Args:
        wrapper:      ModelWrapper used for hidden-state extraction.
        layers:       Layer indices whose hidden states are concatenated as features.
        probe_type:   "logistic" (fast) or "mlp" (more capacity).
    """

    def __init__(
        self,
        wrapper: ModelWrapper,
        layers: Optional[List[int]] = None,
        probe_type: str = "logistic",
    ) -> None:
        self.wrapper = wrapper
        self.layers = layers or [-1, -4, -8]
        self.probe_type = probe_type

        self.scaler = StandardScaler()
        self.classifier = (
            LogisticRegression(max_iter=500, C=1.0, solver="lbfgs")
            if probe_type == "logistic"
            else MLPClassifier(
                hidden_layer_sizes=(256,), max_iter=200, early_stopping=True
            )
        )
        self._is_fitted = False

    # ------------------------------------------------------------------
    # Feature extraction
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _extract_features(
        self, prompts: List[str], batch_size: int = 8
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns:
            features:  (N, K*hidden_dim)   — concatenated hidden states
            entropies: (N,)                 — avg next-token entropy
        """
        all_features = []
        all_entropies = []

        for i in range(0, len(prompts), batch_size):
            batch = prompts[i : i + batch_size]
            enc = self.wrapper.encode(batch)
            input_ids = enc["input_ids"].to(self.wrapper.device)
            attn_mask = enc["attention_mask"].to(self.wrapper.device)

            out = self.wrapper.model(
                input_ids, attention_mask=attn_mask, output_hidden_states=True
            )

            # Hidden states from specified layers — last token position
            hs_parts = []
            for layer_idx in self.layers:
                resolved = self.wrapper._resolve_layer_idx(layer_idx)
                hs = out.hidden_states[resolved + 1][:, -1, :].float()  # (B, D)
                hs_parts.append(hs.cpu().numpy())
            features = np.concatenate(hs_parts, axis=-1)  # (B, K*D)
            all_features.append(features)

            # Next-token entropy at prompt boundary
            next_logits = out.logits[:, -1, :].float()  # (B, V)
            p = F.softmax(next_logits, dim=-1)
            ent = -(p * (p + 1e-12).log()).sum(dim=-1).cpu().numpy()  # (B,)
            all_entropies.append(ent)

        return np.vstack(all_features), np.concatenate(all_entropies)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(
        self,
        prompts: List[str],
        labels: List[int],
        batch_size: int = 8,
    ) -> "HallucinationProbe":
        """
        Train the probe.

        Args:
            prompts:  Input prompts (question / context only, no answer).
            labels:   Binary labels: 1 = hallucinated, 0 = factual.
            batch_size: Batch size for hidden-state extraction.
        """
        X, entropies = self._extract_features(prompts, batch_size)
        X_aug = np.concatenate([X, entropies[:, None]], axis=-1)  # append entropy
        X_scaled = self.scaler.fit_transform(X_aug)
        self.classifier.fit(X_scaled, np.array(labels))
        self._is_fitted = True
        print(
            f"Probe trained on {len(prompts)} examples "
            f"({sum(labels)} hallucinated, {len(labels)-sum(labels)} factual)."
        )
        return self

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    @torch.no_grad()
    def score(self, prompt: str) -> Tuple[float, float]:
        """
        Returns (risk_score, prompt_entropy).

        risk_score ∈ [0,1]:  probability that the next generation will hallucinate.
        prompt_entropy:      Shannon entropy of next-token distribution (nats).
        """
        assert self._is_fitted, "Call fit() or load() before scoring."

        enc = self.wrapper.encode([prompt])
        input_ids = enc["input_ids"].to(self.wrapper.device)
        attn_mask = enc["attention_mask"].to(self.wrapper.device)

        out = self.wrapper.model(
            input_ids, attention_mask=attn_mask, output_hidden_states=True
        )

        hs_parts = []
        for layer_idx in self.layers:
            resolved = self.wrapper._resolve_layer_idx(layer_idx)
            hs = out.hidden_states[resolved + 1][0, -1, :].float().cpu().numpy()
            hs_parts.append(hs)
        features = np.concatenate(hs_parts)[None, :]  # (1, K*D)

        next_logits = out.logits[0, -1, :].float()
        p = F.softmax(next_logits, dim=-1)
        entropy = -(p * (p + 1e-12).log()).sum().item()

        X_aug = np.concatenate([features, [[entropy]]], axis=-1)
        X_scaled = self.scaler.transform(X_aug)
        risk_score = float(self.classifier.predict_proba(X_scaled)[0, 1])

        return risk_score, entropy

    def batch_score(
        self, prompts: List[str], batch_size: int = 8
    ) -> List[Tuple[float, float]]:
        X, entropies = self._extract_features(prompts, batch_size)
        X_aug = np.concatenate([X, entropies[:, None]], axis=-1)
        X_scaled = self.scaler.transform(X_aug)
        probs = self.classifier.predict_proba(X_scaled)[:, 1]
        return [(float(r), float(e)) for r, e in zip(probs, entropies)]

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(
                {
                    "scaler": self.scaler,
                    "classifier": self.classifier,
                    "layers": self.layers,
                    "probe_type": self.probe_type,
                    "_is_fitted": self._is_fitted,
                },
                f,
            )

    def load(self, path: str) -> "HallucinationProbe":
        with open(path, "rb") as f:
            state = pickle.load(f)
        self.scaler = state["scaler"]
        self.classifier = state["classifier"]
        self.layers = state["layers"]
        self.probe_type = state["probe_type"]
        self._is_fitted = state["_is_fitted"]
        return self
