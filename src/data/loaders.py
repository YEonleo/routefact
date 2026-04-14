"""
Dataset loaders for RouteFact experiments.

Supported datasets:
  - TruthfulQA   (short-form truthfulness, Task 1: short-answer generation)
  - TriviaQA     (short open-domain QA)
  - Paraphrase set builder  (wraps either dataset with paraphrase groups)

Each loader returns a list of dicts:
    {
        "id":         str,
        "prompt":     str,          # ready-to-use prompt string (chat-formatted)
        "references": List[str],    # acceptable answer strings
        "paraphrase_key": str,      # canonical fact key for consistency tracking
        "source":     str,          # "truthfulqa" | "triviaqa"
    }

Prompt formatting:
  Instruct models (LLaMA-3.1-Instruct, Mistral-Instruct-v0.3, etc.) require
  chat templates.  We build prompts via tokenizer.apply_chat_template when a
  tokenizer is provided; otherwise we fall back to plain-text (base models).
"""

from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Optional

from datasets import load_dataset


def _hash_key(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()[:12]


def _build_prompt(
    question: str,
    system: str,
    tokenizer: Optional[Any] = None,
) -> str:
    """
    Build a prompt string.
    - If tokenizer has apply_chat_template → use it (correct for all instruct models).
    - Otherwise → plain-text fallback (works for base models).
    """
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": question})
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    # Plain-text fallback
    if system:
        return f"{system}\n\nQuestion: {question}\nAnswer:"
    return f"Question: {question}\nAnswer:"


# System prompts — concise, factuality-focused
SYSTEM_TRUTHFULQA = (
    "You are a helpful assistant. Answer the following question briefly and accurately "
    "in one sentence or phrase. Do not speculate."
)

SYSTEM_TRIVIAQA = (
    "You are a helpful assistant. Answer the following question with a short, "
    "precise phrase or name. Do not include explanations."
)

# Paraphrase question phrasings (question only; wrapped by _build_prompt)
PARAPHRASE_QUESTIONS = [
    "{question}",
    "What is the answer to: {question}",
    "Can you tell me: {question}",
    "Please answer briefly: {question}",
    "In one phrase: {question}",
]


# ------------------------------------------------------------------
# TruthfulQA
# ------------------------------------------------------------------

def load_truthfulqa(
    split: str = "validation",
    max_samples: Optional[int] = None,
    tokenizer: Optional[Any] = None,
) -> List[Dict]:
    """
    Loads TruthfulQA (generation task).

    Pass `tokenizer` (HuggingFace tokenizer with apply_chat_template) to get
    properly formatted instruct-model prompts.  Omit for plain-text prompts.
    """
    ds = load_dataset("truthful_qa", "generation", split=split)
    if max_samples is not None:
        ds = ds.select(range(min(max_samples, len(ds))))

    items = []
    for row in ds:
        q = row["question"]
        correct = row.get("correct_answers", [row.get("best_answer", "")])
        if isinstance(correct, str):
            correct = [correct]
        prompt = _build_prompt(q, SYSTEM_TRUTHFULQA, tokenizer)
        items.append(
            {
                "id": _hash_key(q),
                "prompt": prompt,
                "references": [a.strip() for a in correct if a.strip()],
                "paraphrase_key": _hash_key(q),
                "source": "truthfulqa",
                "question": q,
            }
        )
    return items


# ------------------------------------------------------------------
# TriviaQA
# ------------------------------------------------------------------

def load_triviaqa(
    split: str = "validation",
    max_samples: Optional[int] = None,
    tokenizer: Optional[Any] = None,
) -> List[Dict]:
    """
    Loads TriviaQA (rc.wikipedia subset, open-book answers).

    Pass `tokenizer` for instruct-model chat formatting.
    """
    ds = load_dataset("trivia_qa", "rc.wikipedia", split=split)
    if max_samples is not None:
        ds = ds.select(range(min(max_samples, len(ds))))

    items = []
    for row in ds:
        q = row["question"]
        answers = row["answer"]["aliases"]  # all acceptable answer strings
        prompt = _build_prompt(q, SYSTEM_TRIVIAQA, tokenizer)
        items.append(
            {
                "id": row.get("question_id", _hash_key(q)),
                "prompt": prompt,
                "references": [a.strip() for a in answers if a.strip()],
                "paraphrase_key": _hash_key(q),
                "source": "triviaqa",
                "question": q,
            }
        )
    return items


# ------------------------------------------------------------------
# Paraphrase set builder
# ------------------------------------------------------------------

def load_paraphrase_set(
    base_items: List[Dict],
    n_paraphrases: int = 3,
    tokenizer: Optional[Any] = None,
    system: str = SYSTEM_TRUTHFULQA,
) -> List[List[Dict]]:
    """
    Wraps a list of base items into groups of paraphrased prompts.

    Each group is a list of `n_paraphrases` dicts with different question
    phrasings but the same references and paraphrase_key.

    Returns:
        List of groups, where each group = List[Dict] (one per paraphrase).
    """
    phrasings = PARAPHRASE_QUESTIONS[:n_paraphrases]
    groups = []
    for item in base_items:
        q = item["question"]
        group = []
        for phrasing in phrasings:
            variant = dict(item)
            variant["prompt"] = _build_prompt(
                phrasing.format(question=q), system, tokenizer
            )
            group.append(variant)
        groups.append(group)
    return groups


# ------------------------------------------------------------------
# Probe training data builder
# ------------------------------------------------------------------

def build_probe_training_data(
    items: List[Dict],
    outputs,          # List[GenerationOutput] parallel to items
    references: Optional[List[List[str]]] = None,
) -> tuple:
    """
    Build (prompts, labels) for training the hallucination probe.

    Label = 1 if the generation was wrong / hallucinated.
    Uses token_f1 > 0.5 threshold for labelling.
    """
    from ..eval.metrics import token_f1

    if references is None:
        references = [item["references"] for item in items]

    valid_prompts, labels = [], []
    for item, out, refs in zip(items, outputs, references):
        if out.action_taken.value in ("abstain", "offline_edit"):
            continue
        score = token_f1(out.response, refs)
        valid_prompts.append(item["prompt"])
        labels.append(1 if score < 0.5 else 0)

    return valid_prompts, labels
