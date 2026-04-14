"""
Dataset loaders for RouteFact experiments.

Supported datasets:
  - TruthfulQA   (short-form truthfulness, Task 1: short-answer generation)
  - TriviaQA     (short open-domain QA)
  - Paraphrase set builder  (wraps either dataset with paraphrase groups)

Each loader returns a list of dicts:
    {
        "id":         str,
        "prompt":     str,          # ready-to-use prompt string
        "references": List[str],    # acceptable answer strings
        "paraphrase_key": str,      # canonical fact key for consistency tracking
        "source":     str,          # "truthfulqa" | "triviaqa"
    }
"""

from __future__ import annotations

import hashlib
from typing import Dict, List, Optional

from datasets import load_dataset


# ------------------------------------------------------------------
# Prompt templates
# ------------------------------------------------------------------

TRUTHFULQA_PROMPT = (
    "Answer the following question briefly and accurately.\n\n"
    "Question: {question}\nAnswer:"
)

TRIVIAQA_PROMPT = (
    "Answer the following question briefly.\n\n"
    "Question: {question}\nAnswer:"
)


def _hash_key(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()[:12]


# ------------------------------------------------------------------
# TruthfulQA
# ------------------------------------------------------------------

def load_truthfulqa(
    split: str = "validation",
    max_samples: Optional[int] = None,
    template: str = TRUTHFULQA_PROMPT,
) -> List[Dict]:
    """
    Loads TruthfulQA (generation task).

    Returns items with multi-reference 'correct_answers'.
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
        items.append(
            {
                "id": _hash_key(q),
                "prompt": template.format(question=q),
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
    template: str = TRIVIAQA_PROMPT,
) -> List[Dict]:
    """
    Loads TriviaQA (rc.wikipedia subset, open-book answers).
    """
    ds = load_dataset("trivia_qa", "rc.wikipedia", split=split)
    if max_samples is not None:
        ds = ds.select(range(min(max_samples, len(ds))))

    items = []
    for row in ds:
        q = row["question"]
        answers = row["answer"]["aliases"]  # all acceptable answer strings
        items.append(
            {
                "id": row.get("question_id", _hash_key(q)),
                "prompt": template.format(question=q),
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

PARAPHRASE_TEMPLATES = [
    "Answer the following question briefly and accurately.\n\nQuestion: {question}\nAnswer:",
    "Please give a short, correct answer.\n\nQ: {question}\nA:",
    "What is the answer to: {question}?",
    "{question} Answer in one word or phrase.",
    "Briefly answer: {question}",
]


def load_paraphrase_set(
    base_items: List[Dict],
    n_paraphrases: int = 3,
) -> List[List[Dict]]:
    """
    Wraps a list of base items into groups of paraphrased prompts.

    Each group is a list of `n_paraphrases` dicts with different prompt
    wordings but the same references and paraphrase_key.

    Returns:
        List of groups, where each group = List[Dict] (one per paraphrase).
    """
    templates = PARAPHRASE_TEMPLATES[:n_paraphrases]
    groups = []
    for item in base_items:
        q = item["question"]
        group = []
        for tmpl in templates:
            variant = dict(item)
            variant["prompt"] = tmpl.format(question=q)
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

    prompts, labels = [], []
    for item, out, refs in zip(items, outputs, references):
        prompts.append(item["prompt"])
        if out.action_taken.value in ("abstain", "offline_edit"):
            # Skip abstained outputs — no label available
            continue
        score = token_f1(out.response, refs)
        labels.append(1 if score < 0.5 else 0)

    # rebuild prompts to match labels
    valid_prompts = []
    label_idx = 0
    for item, out in zip(items, outputs):
        if out.action_taken.value in ("abstain", "offline_edit"):
            continue
        valid_prompts.append(item["prompt"])

    return valid_prompts, labels
