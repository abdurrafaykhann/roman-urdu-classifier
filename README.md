# Roman Urdu Customer Message Classifier

A small fine-tuned language model that reads a WhatsApp message sent to a bakery and predicts its **intent** (9 classes) and the customer's **mood** (4 classes). It handles English, Roman Urdu (Urdu typed in English letters), Urdu script and code-mixed text, and plugs into the Sweet Crumbs Bakery WhatsApp agent to show tags in the admin dashboard and flag angry customers for a human. Four approaches are compared on one human-written test set: TF-IDF + logistic regression, a fine-tuned multilingual encoder, a QLoRA-tuned 1.5B instruction model that emits strict JSON, and zero/few-shot prompting of a hosted LLM.

> **Project status (read this first).** All code, data tooling, evaluation harness, serving, demo and agent integration are written and tested (see the test counts below). What is **not** done yet because it needs you, not code: the human-written test set (about 400 messages from volunteers), LLM-generated training data (needs API keys), GPU training runs (Kaggle) and publishing to Hugging Face. **The model comparison table below is therefore empty on purpose.** `RUNBOOK.md` lists the exact commands, in order. Numbers measured on the template validation data are shown only to prove the pipeline runs and must not be read as results.

## Pipeline

```mermaid
flowchart LR
  A[Public data<br/>UCI Roman Urdu, CC BY 4.0] --> N[Normalize + language tag]
  B[LLM-generated bakery messages<br/>Groq / Gemini, cached + resumable] --> N
  T[Template generator<br/>offline fallback] --> N
  N --> D[Exact + near-duplicate removal]
  D --> S[Group split by scenario<br/>+ leakage check]
  H[Volunteer-written messages] --> L[Blind labeling app<br/>PII check, kappa] --> X[(Human TEST + DEV)]
  S --> TR[(train / val)]
  TR --> AUG[Augmentation, train only]
  AUG --> M1[TF-IDF + LR]
  AUG --> M2[XLM-R, 2 heads]
  AUG --> M3[Qwen2.5-1.5B QLoRA -> JSON]
  M4[Groq zero / few-shot]
  M1 & M2 & M3 & M4 --> E[Same eval on human test:<br/>macro-F1, per-language, CIs, latency, cost]
  X --> E
  E --> SHIP[Ship rule -> HF model, Space, ONNX int8, GGUF/Ollama, FastAPI]
  SHIP --> AG[WhatsApp agent:<br/>mood/intent chips + angry flag]
```

## Results (test set: mostly AI-written, human-labeled, plus a human-written part)

The test set has two sources: messages written by an AI assistant (`source=ai_written`, about 280) and messages written by people (`source=human`). All were labeled blind by the maintainer. Every result is reported for the whole set and for the human-written part alone, because AI-written text is easier for models trained on LLM-generated data. Read the human-only numbers as the honest ones.

| Model | Seeds | Intent acc | Intent macro-F1 | Mood acc | Mood macro-F1 | Valid JSON | CPU ms/msg | Size MB | $ / 1k msgs |
|---|---|---|---|---|---|---|---|---|---|
| TF-IDF + LR | 3 | pending | pending | pending | pending | n/a | pending | pending | ~0 |
| XLM-R base, 2 heads | 3 | pending | pending | pending | pending | n/a | pending | pending | pending |
| Qwen2.5-1.5B QLoRA | 3 | pending | pending | pending | pending | pending | pending | pending | pending |
| Groq zero-shot | 1 | pending | pending | pending | pending | pending | n/a | n/a | pending |
| Groq few-shot | 1 | pending | pending | pending | pending | pending | n/a | n/a | pending |

`python scripts/make_report.py` fills this from `runs/*/metrics.json` and refuses to call validation numbers test results.
**Ship decision:** the rule was fixed before any result existed: best mean macro-F1 among models under 100 ms CPU per message; scores within 0.01 count as a tie and go to the smaller model. The encoder is the expected candidate (fast on CPU, explainable with integrated gradients), but the table decides.
Cost notes: self-hosted cost = CPU time x an assumed $0.04/hour 2-vCPU VM; Groq cost = tokens x list price. Both constants are in `src/ruc/eval/cost.py`.

### Per-language results
Filled by the report (English / Roman Urdu / Urdu script / mixed, with message counts). Bootstrap 95% CIs are stored in each `metrics.json`; with about 400 test messages, differences of a few points are noise and the report says so.

### What the pipeline produced so far (not a result)
The TF-IDF baseline on the **validation split of the offline template data** (186 messages, whole templates held out): intent macro-F1 0.74, mood macro-F1 1.00. Mood is perfect only because template mood is set by a few wrapper words, which is exactly why validation numbers must never stand in for the human test set. It does show the validation data is too easy for mood and that the human test set is essential.

## Augmentation ablation
Design: same model, same 5 seeds, train on base / base + each augmentation / all, plus normalizer on/off. A change counts as "helped" only if the mean gain is positive and larger than twice the seed-to-seed standard deviation of the gain (`src/ruc/eval/ablation.py`). Encoder version runs on Kaggle with the same code.

TF-IDF pipeline check on the template validation split (`reports/ablation_tfidf.md`, regenerate with `python scripts/ablation_tfidf.py`; **not test results**): intent macro-F1 base 0.740; spelling variants -0.010 (hurt); typos +0.014, vowels +0.006, code switching +0.007, emoji -0.005, all +0.005 (no clear effect); no normalizer 0.000 (no clear effect). The normalizer changes 5.3% of tokens on the 19.5k-message UCI Roman Urdu corpus and shrinks its vocabulary from 32,255 to 31,594 types (`scripts/normalizer_report.py`), a modest effect because most of that vocabulary is a long tail of rare words.

## Error analysis
`python scripts/make_report.py` groups the shipped model's test failures by cause with transparent rules (label ambiguity, sarcasm, multi-intent, mood-only errors, Urdu script, very short messages, noisy spelling) and prints examples and the top confusions into `reports/results.md`. Causes that data can fix and causes that are label ambiguity are separated in the write-up once real errors exist.

## Explainability
For the encoder: **integrated gradients on the input embeddings** (own implementation, `src/ruc/explain/ig.py`), aggregated from sub-tokens to words, with a completeness check (attributions must sum to the change in the predicted probability). Chosen over raw attention because attention weights are not reliable explanations; occlusion (drop a word, watch the probability) validates IG and explains the TF-IDF model and the ONNX model. The Space shows the words as green/red highlights.

## Try it
```bash
pip install -e .[api,dev]
pytest                                   # 270+ tests, CPU only, no internet
python scripts/prepare_public.py --download       # UCI Roman Urdu (CC BY 4.0, 1.6 MB)
python scripts/generate.py --provider templates   # offline data, no keys
python scripts/build_splits.py
python scripts/eval.py --model tfidf
MODEL_PATH=checkpoints/encoder-s13 uvicorn ruc.serve.api:create_app --factory --port 8100
curl -s localhost:8100/classify -H "content-type: application/json" -d "{\"text\": \"mera order kahan hai!!! 3 ghante ho gaye\", \"explain\": true}"
```

## Links (fill after publishing)
- Model: `https://huggingface.co/<user>/roman-urdu-bakery-classifier`
- Dataset: `https://huggingface.co/datasets/<user>/sweet-crumbs-messages`
- Demo Space: `https://huggingface.co/spaces/<user>/roman-urdu-bakery-demo`
- `scripts/push_to_hub.py --dry-run` shows exactly what would be uploaded; you run it with your own token.

## Offline with Ollama
Only the LLM can run in Ollama (an XLM-R classifier cannot), so this is the offline generative alternative.
```bash
bash scripts/export_gguf.sh checkpoints/lora-s13          # merge adapter, convert, quantise (Q4_K_M, Q8_0)
ollama create sweetcrumbs-classifier -f ollama/Modelfile
ollama run sweetcrumbs-classifier "mera order kahan hai bhai"
python scripts/bench_cpu.py --encoder checkpoints/encoder-s13 --onnx onnx/encoder --ollama sweetcrumbs-classifier   # speed table -> reports/speed.md
```

## WhatsApp agent integration
`docs/whatsapp-agent-integration.patch` (also a branch `feat/message-classifier` in the agent repo, not merged) adds: a safe classifier client (2 s timeout, falls back to current behaviour), a `message_tags` table, intent/mood chips in the dashboard inbox, and auto-flagging of confidently angry customers into a high-priority escalation with one apology and a kill switch. The agent's own suite passes with it (225 tests, 16 new). See `docs/whatsapp-agent-PR.md`.

## Repository map
`src/ruc/` normalizer, augmentations, language tagging, strict-JSON parser, data/ (public loaders, dedupe, group split, leakage), gen/ (LLM clients with cache/resume/backoff, scenarios, templates), human/ (cards, PII check, kappa, labeling store), models/ (TF-IDF, encoder, LoRA, prompting), eval/ (metrics, CIs, ablation, errors, ship rule, report), explain/, serve/ (backends, FastAPI). `tools/` Gradio collection and labeling apps. `scripts/` entry points. `notebooks/` EDA and Kaggle training. `space/` the demo.

## Tests
CPU-only, no GPU, no internet: normalizer, augmentations, split and leakage (including a deliberately leaky fixture that must fail), dedupe, JSON parsing, metrics, ablation rule, generation cache/resume/quota with a fake client, human-set tooling, encoder and LoRA training on tiny random models, integrated gradients completeness, ONNX export parity, API. GitHub Actions runs ruff and pytest on Python 3.11 (heavy-dependency tests skip when torch is absent).

## What I would improve next
1. Collect more real messages (a few hundred from the actual business, with consent) and measure the synthetic-to-real gap directly.
2. A second annotator on the whole test set, and a mood scale agreed with the shop owner (what counts as "angry" is a business decision).
3. Tune the angry-flag threshold on real chats for precision, and add a "calm down" template reply before handoff.
4. Try Qwen3-1.7B and a distilled multilingual encoder; compare against the fine-tuned LLM at equal latency.
5. Active learning: send low-confidence and flagged messages to the labeling app.
6. Voice notes (very common on WhatsApp): add speech-to-text in front.

## Licenses and data
Code: MIT. Data licenses and provenance: `DATA_LICENSES.md`. Labeling rules and tricky cases: `LABELS.md`. Base models: XLM-RoBERTa (MIT), Qwen2.5-1.5B-Instruct (Apache-2.0). The bakery is fictional; no real customer data is used anywhere.
