# 03 — QLoRA Fine-Tuned JSON API Extractor (`Qwen2.5-3B-Instruct`)

Fine-tuning a **3B open-weight LLM** (`Qwen2.5-3B-Instruct`) using **4-bit QLoRA + Unsloth** on Google Colab to convert messy natural-language DevOps requests into **strict, Pydantic-validated JSON API payloads** across 4 automation actions (`scale_service`, `restart_pod`, `create_incident`, `toggle_feature_flag`).

## Architecture

```mermaid
flowchart LR
    A["Natural Language Request"] --> B["Fine-Tuned Qwen2.5-3B (QLoRA / GGUF)"]
    B --> C["Pydantic Discriminated Union Validator"]
    C -->|Valid| D["Strict JSON API Payload"]
    C -->|Invalid| E["Structured Schema Error"]
```

## Workflow: Local Repo + Google Colab T4 GPU

1. **Local:** Generate & validate `train.jsonl` (240), `val.jsonl` (32), and `test.jsonl` (48) against `src/schemas.py`.
2. **Google Colab (Free T4 15 GB VRAM):** Run [notebooks/qlora_finetune_qwen25_3b.ipynb](./notebooks/qlora_finetune_qwen25_3b.ipynb) to:
   - Evaluate the **base** `Qwen2.5-3B-Instruct` model (`base_3b_predictions.jsonl`)
   - Fine-tune with QLoRA (`r=16`, `lora_alpha=16`, 3 epochs)
   - Evaluate the **fine-tuned** model (`finetuned_3b_predictions.jsonl`)
   - Export LoRA adapter + `q4_k_m` GGUF for local Ollama
3. **Local:** Run `evals/run_evals.py` to generate the final comparison table and serve via FastAPI (`app.py`) or CLI (`cli.py`).

## Quick Start

### 1. Create virtual environment & install dependencies
```bash
cd 03-qlora-json-extractor
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Deterministic Unit Tests (Offline)
```bash
pytest -v
```

### 3. Regenerate Dataset (Optional — already pre-generated in `data/`)
```bash
python scripts/generate_dataset.py
```

### 4. Train on Google Colab
1. Open [notebooks/qlora_finetune_qwen25_3b.ipynb](./notebooks/qlora_finetune_qwen25_3b.ipynb) in Google Colab.
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Upload `data/train.jsonl`, `data/val.jsonl`, and `data/test.jsonl`.
4. Run all cells and download `base_3b_predictions.jsonl` and `finetuned_3b_predictions.jsonl` (plus `gguf_model` if you want to run locally via `ollama create qwen25-3b-json-extractor -f Modelfile`).

### 5. Run Evaluation Comparison
```bash
python evals/run_evals.py \
  --preds "Base Qwen2.5-3B"=evals/base_3b_predictions.jsonl \
  --preds "Fine-Tuned Qwen2.5-3B (QLoRA)"=evals/finetuned_3b_predictions.jsonl \
  --run-baseline gemini
```

## Benchmark Results (Update After Running Colab)

| Model | JSON Parse % | Schema Valid % | Action Match % | Exact Match % | Avg Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Base `Qwen2.5-3B-Instruct` | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| Prompted Large Model (`gemini-2.5-flash`) | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| Fine-Tuned `Qwen2.5-3B-Instruct` (QLoRA) | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |

See [LEARNING_GUIDE.md](./LEARNING_GUIDE.md) for the engineering & interview breakdown of LoRA, QLoRA, and fine-tuning vs. RAG.
