# RouteFact-lite

**Failure-Type-Aware Routing for Hallucination Control in LLMs**

> Not all hallucinations are the same — so why treat them with the same intervention?

---

## Overview

RouteFact reframes hallucination mitigation as a **routing problem**:

| Failure Type | Signal | Action |
|---|---|---|
| Low risk | probe score < 0.25 | No-op (greedy) |
| Expression failure | mid risk + low entropy | Activation steering |
| Uncertain | mid risk + high entropy | Monitoring decode |
| Knowledge absent | high risk / consistent failure | Abstain + offline edit flag |

The controller selects the cheapest effective action per instance:

$$a^* = \arg\max_{a \in \mathcal{A}} \; \mathbb{E}[\text{Gain}(a \mid z_t)] - \lambda \cdot \text{Cost}(a)$$

where $z_t$ = prompt hidden states + next-token entropy.

---

## Project Structure

```
exp1/
├── src/
│   ├── models/model_wrapper.py       # HF model + hidden-state hooks
│   ├── baselines/
│   │   ├── greedy.py                 # No-op baseline
│   │   ├── contrastive_decoding.py   # CD (Li et al. 2022)
│   │   ├── dola.py                   # DoLa (Chuang et al. 2023)
│   │   ├── monitoring_decode.py      # Entropy monitoring + rollback
│   │   └── activation_steering.py   # CAA / TruthX-style steering
│   ├── router/
│   │   ├── failure_types.py          # Failure taxonomy + cost model
│   │   ├── probe.py                  # Linear hidden-state probe
│   │   └── routefact.py             # Main router
│   ├── eval/metrics.py               # EM, F1, abstention, paraphrase consistency
│   └── data/loaders.py               # TruthfulQA, TriviaQA, paraphrase sets
└── experiments/
    ├── train_probe.py
    ├── train_steering_vec.py
    ├── run_baseline.py
    ├── run_routefact.py
    └── run_ablation.py
```

---

## Baselines

| Method | Family | Reference |
|---|---|---|
| Greedy | No intervention | — |
| Contrastive Decoding | Decoding | Li et al. 2022 |
| DoLa | Decoding | Chuang et al. 2023 |
| Monitoring Decode | Decoding | HALLUCANA / DSVD / ActLCD |
| Activation Steering | Steering | CAA / TruthX / SAKE |
| **RouteFact** | **Routing** | this work |

---

## Quick Start

```bash
pip install -r requirements.txt

# 1. Compute steering vector (CAA)
python experiments/train_steering_vec.py \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --output checkpoints/steering_vec.pt

# 2. Train hallucination probe
python experiments/train_probe.py \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --dataset truthfulqa \
    --output checkpoints/probe.pkl

# 3. Run a baseline
python experiments/run_baseline.py \
    --baseline greedy \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --dtype bfloat16 \
    --dataset truthfulqa \
    --n_samples 200

# 4. Run RouteFact
python experiments/run_routefact.py \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --dtype bfloat16 \
    --dataset truthfulqa \
    --probe checkpoints/probe.pkl \
    --steering_vec checkpoints/steering_vec.pt

# 5. Ablation study
python experiments/run_ablation.py \
    --probe checkpoints/probe.pkl \
    --steering_vec checkpoints/steering_vec.pt
```

Or run the full pipeline at once:
```bash
bash run_all.sh
```

---

## Experiments

**Task 1 — Short-form truthfulness** (TruthfulQA)
Router reduces unnecessary interventions while maintaining factuality.

**Task 2 — Long-form factual generation** (TriviaQA)
Per-claim F1 measured under matched response length.

**Task 3 — Paraphrase consistency**
Facts that fail consistently across ≥3 paraphrases → flagged as offline edit candidates.

### Key Ablations

| Config | Arms enabled |
|---|---|
| `greedy_no_routing` | none |
| `decode_only` | monitoring\_decode |
| `steer_only` | activation\_steer |
| `mixed_no_cost` | all arms, λ=0 |
| `mixed_full` | all arms, λ=0.3 |

---

## Metrics

- **EM / F1** — factuality
- **Abstention rate** — fraction of abstained outputs
- **Intervention rate** — fraction of non-NOOP actions
- **Paraphrase consistency** — agreement across paraphrase groups
- **Routing overhead** (ms) — probe latency added per call

---

## Requirements

- Python ≥ 3.10
- PyTorch ≥ 2.1
- Transformers ≥ 4.40
- scikit-learn, datasets, evaluate

**Recommended models (2024–2025 standard):**

| Role | Model |
|---|---|
| Primary | `meta-llama/Llama-3.1-8B-Instruct` |
| Secondary | `mistralai/Mistral-7B-Instruct-v0.3` |
| CD amateur | `meta-llama/Llama-3.2-1B-Instruct` |
| Large (optional) | `meta-llama/Llama-3.1-70B-Instruct` (load_in_8bit=True) |

Use `--dtype bfloat16` for LLaMA-3.x (avoids fp16 overflow).
