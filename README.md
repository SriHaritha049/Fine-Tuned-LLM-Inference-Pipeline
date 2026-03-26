# LLM Inference Optimization — Fine-Tuning Phi-2 for Medical QA with QLoRA

Fine-tuning Microsoft's Phi-2 (2.7B) on medical question-answering using QLoRA, with Braintrust observability and vLLM serving. Includes ROUGE evaluation comparing base vs fine-tuned model, Braintrust tracing for observability, and a vLLM + FastAPI benchmark harness.

---

## Results

| Metric | Value |
|---|---|
| Base ROUGE-L | 0.1358 |
| Fine-tuned ROUGE-L | 0.1469 |
| ROUGE-L Improvement | **8.2%** |
| Trainable Parameters | 0.93% (26M / 2.8B) |
| Training Loss | 1.43 (1000 steps) |
| Training Examples | 450 |

---

## What This Project Does

- Fine-tunes Phi-2 (2.7B) on the **MedReason** dataset using QLoRA — 8-bit quantization + LoRA adapters on attention and feed-forward layers
- Reduces GPU memory by ~75% vs full fine-tuning by freezing base weights and training only low-rank adapter matrices
- Measures improvement with ROUGE-L evaluation on held-out test set
- Integrates **Braintrust** for observability — logs inputs, outputs, expected answers, and latency across all evaluation runs
- Serves the merged fine-tuned model with **vLLM** behind a **FastAPI** endpoint
- Benchmarks vLLM vs HuggingFace pipeline for latency and tokens/sec

---

## Tech Stack

| Category | Tools |
|---|---|
| Model | Microsoft Phi-2 (2.7B) |
| Fine-tuning | QLoRA, PEFT, bitsandbytes (8-bit) |
| Training | HuggingFace Trainer, Accelerate |
| Dataset | UCSC-VLAA/MedReason |
| Evaluation | ROUGE-L, Braintrust |
| Serving | vLLM, FastAPI, uvicorn |

---

## Architecture

```
MedReason Dataset (500 examples)
        ↓
Format: ### question / ### option / ### answer with reasoning
        ↓
Tokenize (max_length=512, padding_side=left)
        ↓
Phi-2 Base (8-bit, frozen) + LoRA Adapters (Wqkv, fc1, fc2)
        ↓
Train 1000 steps — paged_adamw_8bit, lr=2.5e-5
        ↓
Evaluate: ROUGE-L base vs fine-tuned → 8.2% improvement
        ↓
Merge adapter → Save merged model
        ↓
vLLM + FastAPI serving → Benchmark latency & tokens/sec
        ↓
All results logged to Braintrust
```

---

## LoRA Configuration

```python
LoraConfig(
    r=32,                              # Rank of adapter matrices
    lora_alpha=64,                     # Scaling factor
    target_modules=["Wqkv", "fc1", "fc2"],  # Phi-2 attention + feed-forward
    lora_dropout=0.05,
    task_type="CAUSAL_LM"
)
```

Only 26M out of 2.8B parameters are trained — the base model weights stay completely frozen.

---

## Dataset

**MedReason** (UCSC-VLAA) — 33,000 medical reasoning problems across internal medicine, surgery, pediatrics, and more. Each example contains:
- `question` — clinical scenario or anatomy question
- `options` — multiple choice answers
- `answer` — correct answer with explanation
- `reasoning` — step-by-step reasoning chain

We use 500 examples (450 train / 50 test).

---

## Prompt Format

```
Given the question and option generate a answer and reasoning.
### question: <clinical question>
### option: <answer choices>

### answer with reasoning: <correct answer> and <reasoning chain>
```

---

## Braintrust Observability

Every evaluation run is logged to Braintrust with:
- Input question
- Model output
- Expected answer
- Latency (ms)
- Model variant (base vs fine-tuned vs vLLM)

This enables qualitative comparison beyond just ROUGE scores — you can inspect individual answers in the Braintrust dashboard.

---
