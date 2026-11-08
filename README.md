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

## Results (275 test messages, labeled blind by the maintainer)

The test set has two sources: 223 messages written by an AI assistant (`source=ai_written`) and 52 written by a person (`source=human`). AI-written text is easier, especially for models trained on LLM-generated data, so **read the human-written column as the honest number**. With 52 messages it has wide error bars; treat differences of a few points as noise.

| Model | Seeds | Intent acc | Intent macro-F1 | Mood acc | Mood macro-F1 | Valid JSON | CPU ms/msg | Size | $ / 1k msgs |
|---|---|---|---|---|---|---|---|---|---|
| TF-IDF + logistic regression | 3 (deterministic) | 0.680 | 0.693 | 0.687 | 0.645 | n/a | 1.5 | 10 MB | ~0 |
| Zero-shot Groq `qwen3.8-27b` | 1 | 0.902 | 0.903 | 0.927 | 0.877 | 100% | n/a (hosted) | n/a | ~0.32 |
| Zero-shot Gemini `3.1-flash-lite` | 1 | 0.891 | 0.895 | 0.945 | 0.937 | 98.5% | n/a (hosted) | n/a | ~0.32 |
| Few-shot (same models) | | pending: free-tier daily quota used up, rerun after reset | | | | | | | |
| XLM-R base, 2 heads | 3 | pending (Kaggle run) | | | | | | | |
| Qwen2.5-1.5B QLoRA, JSON output | 3 | pending (Kaggle run) | | | | | | | |

Macro-F1 on the human-written 52 vs the AI-written 223 messages (`reports/results.md`):

| Model | AI-written (intent / mood) | Human-written (intent / mood) |
|---|---|---|
| TF-IDF | 0.709 / 0.647 | 0.621 / 0.572 |
| Zero-shot qwen3.8-27b | 0.912 / 0.892 | 0.836 / 0.808 |
| Zero-shot Gemini 3.1-flash-lite | 0.929 / 0.965 | 0.748 / 0.825 |

What this shows so far: (1) a zero-shot LLM beats the TF-IDF baseline by about 20 intent and 25-30 mood macro-F1 points; (2) every model scores lower on the human-written messages, as expected, and the gap is largest for Gemini on intent (0.93 vs 0.75); (3) TF-IDF is nearly blind on Urdu script (intent macro-F1 0.29, against 0.76 on English); the LLMs stay between 0.92 and 0.94 there; (4) the hosted LLMs are strong but need internet, cost money at scale and cannot be inspected, which is the case for the fine-tuned small models still to be trained.

**Ship decision (provisional).** The rule was fixed before any result existed: best mean macro-F1 among models under 100 ms CPU per message, scores within 0.01 counted as a tie and given to the smaller model. Hosted APIs have no CPU latency, so they cannot win under this rule. Today only TF-IDF is eligible, so the report names it, marked provisional. The fine-tuned encoder and LoRA model decide the real winner once the Kaggle runs are in.

Cost notes: self-hosted cost = CPU time x an assumed $0.04/hour 2-vCPU VM; hosted cost = tokens x list price. Constants live in `src/ruc/eval/cost.py`. Hosted-model rows use free-tier access, so their real cash cost to me was $0; the figure is the list-price equivalent.

### Per-language results
`reports/results.md` has intent and mood macro-F1 by language (English 81, Roman Urdu 91, Urdu script 53, mixed 50 messages). Bootstrap 95% CIs are stored in each `metrics.json`.

### Test-set quality
Labels were checked against the writer's intent for the AI-written messages: intent agreement 94.7% (kappa 0.94), mood 94.3% (kappa 0.90). The 5% disagreements are mostly `price_or_menu` vs `other` and neutral vs unhappy. That is a ceiling on how well anything can score on these labels.

## Augmentation ablation
Design: same model, same 5 seeds, train on base / base + each augmentation / all, plus normalizer on/off. A change counts as "helped" only if the mean gain is positive and larger than twice the seed-to-seed standard deviation of the gain (`src/ruc/eval/ablation.py`). Encoder version runs on Kaggle with the same code.

TF-IDF + logistic regression on the 275-message test set, 5 seeds (`reports/ablation_tfidf.md`; the encoder version runs on Kaggle with the same code). A change counts only if the mean gain is positive, beyond twice the seed spread and at least 0.02 macro-F1 (a smaller gain is inside the noise of a test set this size):

- **Intent:** nothing clearly helped. Base 0.693; code switching +0.009, typos +0.003, emoji +0.001, spelling -0.001, vowels -0.002, all five together -0.002; no normalizer +0.006. All "no clear effect".
- **Mood:** dropping vowels **hurt** (0.645 -> 0.617, -0.028). Typos were borderline (-0.020, just under the threshold). Spelling variants (+0.006), emoji, code switching and the normalizer on/off made no clear difference.
- So for a bag-of-characters model, these augmentations are not worth adding by default; the normalizer neither helps nor hurts here. Whether they help the encoder is open until the Kaggle runs finish.
- The normalizer rewrites 5.3% of tokens on the 19.5k-message UCI Roman Urdu corpus and shrinks its vocabulary from 32,255 to 31,594 types (`scripts/normalizer_report.py`), a modest effect because most of that vocabulary is a long tail of rare words.

## Error analysis
Generated by `python scripts/make_report.py` into `reports/results.md` with transparent rules. For the TF-IDF baseline, 142 of 275 test messages (52%) have a wrong intent or mood. Causes by first matching rule: mood-only errors 54, uncategorised 39, Urdu script 27, multi-intent 18, sarcasm 2, very short 2. Main findings:

- **Mood is the weak spot of the baseline.** It over-predicts `happy` and `angry` on neutral messages (neutral to happy 26, to unhappy 13, to angry 12) because mood words overlap with ordinary request words in its n-grams.
- **Urdu script:** TF-IDF intent macro-F1 is 0.29 on Urdu script and 0.76 on English. The training data contains much less Urdu script, and character n-grams from the LLM-generated text transfer poorly to human typing.
- **Confused intents:** `other` vs `price_or_menu` (10), `delivery_or_area` vs `order` (8), `complaint` vs `custom_cake` (6). Several of these are label-boundary cases (for example "address change" can be an order or a delivery question), so some errors are label ambiguity, not model mistakes. The two annotators' agreement ceiling is about 95%.
- Error analysis for the fine-tuned models is added after their runs.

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
