# Learning Guide — Practical QLoRA Fine-Tuning

## 1. When to Fine-Tune vs. Prompt vs. RAG
- **Use Prompting** when a large frontier model already solves the task reliably and cost/latency are acceptable.
- **Use RAG** when the model needs **fresh, private, or changing facts** (docs, runbooks, tickets). Fine-tuning does *not* inject reliable up-to-date facts.
- **Use Fine-Tuning** when you need a **small, fast, cheap model** to master a **narrow format, schema, or domain mapping** (like messy ops text → strict JSON API calls without markdown chatter).

## 2. How LoRA & QLoRA Work
- **Full Fine-Tuning** updates all 3B weights → requires ~48+ GB VRAM for weights, gradients, and Adam optimizer states.
- **LoRA (Low-Rank Adaptation)** freezes the base weights $W$ and injects tiny trainable matrices $A \cdot B$ of rank $r$ (here `r=16`, `lora_alpha=16`) into attention & MLP layers (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`). Only ~1–2% of parameters are trained.
- **QLoRA** quantizes the frozen base model to **4-bit NormalFloat (NF4)** and uses an **8-bit paged AdamW** optimizer, shrinking 3B model training into a free **15 GB Google Colab T4 GPU**.

## 3. Why ChatML + Strict Pydantic Validation Matter
- Training data in `data/train.jsonl` uses ChatML `messages` (`system`, `user`, `assistant`) matching `Qwen2.5-3B-Instruct`'s native template.
- Every training target is validated by `src/schemas.py` (`AutomationPayload` discriminated union with `extra="forbid"`) so the model never learns malformed JSON or invalid enum values.

## 4. Reading the Eval Metrics (`evals/run_evals.py`)
- **JSON Parse %:** Can `json.loads` parse the output?
- **Schema Valid %:** Does it pass the strict Pydantic `AutomationPayload` contract (types, enums, bounds, no extra keys)?
- **Action Match %:** Did it pick the right API tool (`scale_service` vs `restart_pod`, etc.)?
- **Exact Match %:** Did *every* field (normalized service name, environment, integer count, boolean flag) match ground truth?
