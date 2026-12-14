# Roman Urdu Customer Message Classifier

Built by **Abdul Rafay Khan**, AI Engineer: [portfolio](https://abdul-rafay-khan-portfolio.khann-rafay04.workers.dev) · [case study](https://abdul-rafay-khan-portfolio.khann-rafay04.workers.dev/work/roman-urdu-classifier)

A small fine-tuned language model that reads a WhatsApp message sent to a bakery and predicts its **intent** (9 classes) and the customer's **mood** (4 classes). It handles English, Roman Urdu (Urdu typed in English letters), Urdu script and code-mixed text, and plugs into the Sweet Crumbs Bakery WhatsApp agent to show tags in the admin dashboard and flag angry customers for a human. Four approaches are compared on one blind-labeled test set (223 AI-written and 52 human-written messages): TF-IDF + logistic regression, a fine-tuned multilingual encoder, a QLoRA-tuned 1.5B instruction model that emits strict JSON, and zero/few-shot prompting of a hosted LLM.

> **Project status.** Data pipeline, labeling tools, four model families, evaluation, ONNX/FastAPI serving, the Gradio demo and the WhatsApp-agent integration are built and tested (283 CPU tests). Trained and evaluated on the test set: TF-IDF, XLM-R (3 seeds), Qwen2.5-1.5B QLoRA (3 seeds), zero-shot Groq and Gemini. **Not done:** Hugging Face publishing (`RUNBOOK.md` has the commands), and a real classifier-service trial against live chats.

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

The test set has two sources: 223 messages written by an AI assistant (`source=ai_written`) and 52 written by a person (`source=human`). AI-written text is easier, so **read the human-written column as the honest number**. It has only 52 messages, so differences of a few points are noise.

| Model | Seeds | Intent acc | Intent macro-F1 | Mood acc | Mood macro-F1 | Valid JSON | CPU ms/msg | Size | $ / 1k msgs |
|---|---|---|---|---|---|---|---|---|---|
| TF-IDF + logistic regression | 3 (deterministic) | 0.680 | 0.693 | 0.687 | 0.645 | n/a | 1.5 | 10 MB | ~0 |
| **XLM-R base, 2 heads (fine-tuned)** | 3 | 0.767 ± 0.022 | **0.771 ± 0.021** | 0.721 ± 0.023 | **0.671 ± 0.019** | n/a | 53 (35 as ONNX fp32) | 1.1 GB | ~0.0006 |
| Qwen2.5-1.5B QLoRA, JSON output (Kaggle, 4-bit inference) | 3 | 0.736 ± 0.018 | 0.745 ± 0.015 | 0.693 ± 0.018 | 0.665 ± 0.019 | 100% | see next row | | |
| same adapter, merged + GGUF Q8_0 in Ollama, CPU only | 1 (seed 13) | 0.775 | 0.781 | 0.767 | 0.714 | 100% | **3,866** (p95 5,335) | 1.6 GB | ~0.043 |
| Zero-shot Groq `qwen3.8-27b` | 1 | 0.902 | 0.903 | 0.927 | 0.877 | 100% | hosted | n/a | ~0.32 list price |
| Zero-shot Gemini `3.1-flash-lite` | 1 | 0.891 | 0.895 | 0.945 | 0.937 | 98.5% | hosted | n/a | ~0.32 list price |
| **Few-shot** Gemini `3.1-flash-lite` (27 train examples in the prompt) | 1 | 0.920 | **0.923** | 0.938 | 0.929 | 100% | hosted | n/a | ~1.06 list price |

Macro-F1 on the 52 human-written vs the 223 AI-written messages (intent / mood):

| Model | AI-written | Human-written |
|---|---|---|
| TF-IDF | 0.709 / 0.647 | 0.621 / 0.572 |
| XLM-R (3 seeds) | 0.805 / 0.640 | 0.607 / 0.759 |
| Qwen QLoRA (3 seeds, Kaggle) | 0.769 / 0.652 | 0.642 / 0.688 |
| Qwen merged GGUF Q8 in Ollama (1 seed) | 0.798 / 0.708 | 0.696 / 0.684 |
| Zero-shot qwen3.8-27b | 0.912 / 0.892 | 0.836 / 0.808 |
| Zero-shot Gemini 3.1-flash-lite | 0.929 / 0.965 | 0.748 / 0.825 |
| Few-shot Gemini 3.1-flash-lite | 0.937 / 0.946 | **0.850 / 0.863** |

**What the numbers say**
1. **Fine-tuning helps, but less than hoped.** Overall, XLM-R beats TF-IDF by 8 intent and 3 mood macro-F1 points. On the human-written messages the encoder's intent score (0.607) is no better than TF-IDF's (0.621); only its mood score is clearly better (0.759 vs 0.572). The fine-tuned models were trained on LLM-written text and lose most of their lead on real typing.
2. **Prompted LLMs are far stronger than any model I trained**: about 12 to 15 intent points and 20 to 27 mood points above XLM-R overall, and ahead on the human-written messages too. Few-shot examples helped the same Gemini model most where it mattered: intent on the human-written messages rose from 0.748 to 0.850 and overall from 0.895 to 0.923, at about 3x the token cost. The trade is that they need internet, send customer text to a third party, and cost money at scale.
3. **Urdu script is the weak spot of the small models** (intent macro-F1: XLM-R 0.55, LoRA 0.47, TF-IDF 0.29, against 0.92 to 0.94 for the LLMs). Only about 15 percent of the training data was in Urdu script and it was LLM-written.
4. **The two fine-tuned models are close, and the LLM is about 100 times slower.** In the Kaggle runs XLM-R and the 4-bit LoRA model are within seed noise of each other. The merged GGUF Q8 version of the LoRA adapter scored higher in the single run I could do locally (intent 0.781, mood 0.714), probably because merging into fp16 weights removes the 4-bit inference error, though one seed cannot prove it. But it needs 3.9 s per message on CPU against 35 ms for the ONNX encoder, so it cannot meet a 100 ms budget.
5. **Angry detection (what the agent integration uses):** on the 31 angry test messages, XLM-R has precision 0.58 and recall 0.81, Gemini zero-shot 0.97 and 0.90, Gemini few-shot 1.00 and 0.87, TF-IDF 0.61 recall. With the small encoder, about 4 in 10 auto-flags would be false alarms.

**Ship decision.** The rule was fixed in `PLAN.md` before any result existed: best mean macro-F1 among models under 100 ms CPU per message; hosted APIs have no CPU latency and cannot win. **Winner under the rule: the XLM-R encoder (seed 42, chosen on the dev set, not the test set), served as ONNX fp32 at about 35 ms per message.** The LoRA model scores slightly higher than the encoder in its local GGUF run but takes 3.9 s per message on CPU, so it is excluded by the latency budget. My recommendation differs from the rule's outcome in one respect: if internet and cost are acceptable, the hosted zero-shot LLM is the more accurate classifier, especially for the angry flag. For the WhatsApp agent I would start with `ANGRY_AUTOFLAG=0` (show the tags only), watch real flags for a few days, and then enable the flag with a higher threshold, or use the LLM for the mood check.

Quantization finding: ONNX export is lossless, but int8 dynamic quantization is 3x faster and 4x smaller at a cost of 9 intent and 11 mood macro-F1 points, so it is not shipped (`reports/quantization.md`).

Cost notes: self-hosted = CPU time at an assumed $0.04/hour; hosted = tokens at list price (the runs themselves used free tiers). Constants in `src/ruc/eval/cost.py`.

### Per-language results
`reports/results.md` has the full per-language tables (English 81, Roman Urdu 91, Urdu script 53, mixed 50 messages). For XLM-R intent: English 0.85, mixed 0.94, Roman Urdu 0.68, Urdu script 0.55. Bootstrap 95% CIs are in each `metrics.json` (XLM-R seed 42: intent 0.73 to 0.83, mood 0.62 to 0.74).

### Test-set quality
Against the writer's intended labels for the AI-written messages, the maintainer's labels agree on intent 94.7% (kappa 0.94) and mood 94.3% (kappa 0.90). The disagreements are mostly `price_or_menu` vs `other` and neutral vs unhappy. That is roughly the ceiling for these labels.

## Augmentation ablation
Same model, 3 to 5 seeds, train on base / base + each augmentation / all, plus normalizer on/off. A change counts only if the mean gain is positive, beyond twice the seed spread and at least 0.02 macro-F1 (smaller gains are inside the noise of a 275-message test set). Code: `src/ruc/eval/ablation.py`; full tables in `reports/ablation_encoder.md` and `reports/ablation_tfidf.md`.

**XLM-R (3 seeds each):** nothing cleared the bar. Intent macro-F1 base 0.771; typos +0.020 (borderline, the best single one), emoji +0.010, all five together +0.012, spelling +0.001, vowels +0.001, code switching -0.003, no normalizer -0.004. Mood base 0.671; all five together +0.027 (not beyond the seed spread of 0.043), emoji +0.020, code switching +0.014, vowels +0.013, typos +0.010, spelling -0.001, no normalizer +0.001. So augmentation might help a little, mostly for mood, but the data cannot show it reliably at this sample size.

**TF-IDF (5 seeds):** nothing helped intent (all within ±0.009). Dropping vowels hurt mood (0.645 to 0.617, -0.028); typos were borderline (-0.020). The normalizer on/off made no clear difference for either model.

The normalizer rewrites 5.3% of tokens on the 19.5k-message UCI Roman Urdu corpus and shrinks its vocabulary from 32,255 to 31,594 types (`scripts/normalizer_report.py`), a modest effect because most of that vocabulary is a long tail of rare words. Honest takeaway: spelling variation was not the bottleneck; the gap between LLM-written training data and real typing was.

## Error analysis
`reports/results.md` is generated by `scripts/make_report.py` and groups failures by cause with transparent rules. For the shipped XLM-R (seed 42), 120 of 275 test messages (44%) have a wrong intent or mood. By first matching rule: mood-only errors 59, uncategorised 30, multi-intent 14, Urdu script 13, sarcasm 2, very short 2.

- **Mood is the hard task.** The most common errors are neutral predicted as happy (19), unhappy predicted as neutral (14) and neutral predicted as angry (10). Short confirmations like "yes confirm kar do" or "pls add candles aur knife bhi" get a `happy` mood. The model learned that cheerful words and emoji in the LLM-written data mean happy, but real customers write polite, plain requests. Fix: more neutral, plain-style training data.
- **Label-boundary intents.** `other` predicted as `price_or_menu` (12), `delivery_or_area` as `order` (6), `complaint` as `custom_cake` (4). Several are cases where reasonable people disagree ("address change", "haan ji theek hai, cash pe bhej dein" is an order or a payment message). The labeling agreement of about 95% is a ceiling on what these labels can reward.
- **Urdu script and Roman Urdu are weaker than English and mixed text** for the fine-tuned models (see per-language results). A direct data fix: more and more varied Urdu-script training text.
- **Sarcasm** was rare in the test set (2 failures), so this test set says little about it.

## Explainability
For the encoder: **integrated gradients on the input embeddings** (own implementation, `src/ruc/explain/ig.py`), aggregated from sub-tokens to words, with a completeness check (attributions should sum to the change in the predicted probability). Chosen over raw attention because attention weights are not reliable explanations; occlusion (drop a word, watch the probability) is the cross-check and also explains the TF-IDF and ONNX models. The Space shows the words as green/red highlights.

How reliable is it? `reports/explain_examples.md` shows 7 real messages. Good cases make sense ("mera order kahan hai!!! 3 ghante" -> `hai!!!` drives angry; "Do you deliver to Bahria Town?" -> `deliver`, `town?` drive delivery_or_area). But the check also found limits: the completeness error is large when the model is almost certain (0.84 for "shukriya, cake zabardast tha", 0.28 for one complaint), and IG's word ranking agrees only moderately with occlusion (mean rank correlation 0.42 on those 7 messages). So the demo and the API show the completeness error and the Space warns when it exceeds 0.1. Treat the highlights as a rough guide, not proof.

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
- Model: https://huggingface.co/abdurrafaykhann123/roman-urdu-bakery-classifier
- Dataset: https://huggingface.co/datasets/abdurrafaykhann123/sweet-crumbs-messages
- Live demo: https://roman-urdu-classifier-demo.vercel.app (type a message, compare the small TF-IDF model with a Gemini few-shot model; code in `demo/`). It cannot host the 1.1 GB XLM-R model, so the shipped model's demo with word highlighting runs locally: `MODEL_PATH=onnx/encoder python space/app.py` (the code is in `space/`; Hugging Face now charges for Gradio Spaces).
- `scripts/push_to_hub.py --dry-run` shows exactly what would be uploaded; you run it with your own token.

## Offline with Ollama
Only the LLM can run in Ollama (an XLM-R classifier cannot), so this is the offline generative alternative; the encoder's offline path is the ONNX model (`scripts/export_onnx.py`, `OnnxBackend`). Done and measured on this laptop:
```bash
python scripts/merge_lora.py --adapter checkpoints/lora-s13 --out merged       # LoRA adapter -> merged fp16 model (3 GB)
python llama.cpp/convert_hf_to_gguf.py merged --outfile gguf/ruc-qwen2.5-1.5b-q8_0.gguf --outtype q8_0    # llama.cpp cloned from ggml-org
ollama create sweetcrumbs-classifier -f ollama/Modelfile
ollama run sweetcrumbs-classifier "mera order kahan hai bhai"
python scripts/eval_ollama.py --model sweetcrumbs-classifier --name lora-ollama-q8-cpu-s13 --gguf gguf/ruc-qwen2.5-1.5b-q8_0.gguf
```
Speed on this laptop's CPU, batch size 1, 275 test messages (`reports/results.md`; the laptop has 7.7 GB RAM with little free, which makes the LLM slower than it would be on a normal machine; first load took 87 s):

| Model | median ms / message | p95 | size |
|---|---|---|---|
| XLM-R, ONNX fp32 | 35 | 61 | 1.1 GB |
| XLM-R, PyTorch fp32 | 53 | 66 | 1.1 GB |
| XLM-R, ONNX int8 (not shipped, accuracy loss) | 11 | 15 | 0.28 GB |
| Qwen2.5-1.5B LoRA, GGUF Q8_0 in Ollama, CPU only | 3,866 | 5,335 | 1.6 GB |

All 275 answers were valid JSON. A 4-bit Q4_K_M GGUF would be smaller and faster but needs llama.cpp compiled (`scripts/export_gguf.sh` does it); I did not build it. The shipped offline artifact is the encoder.

## WhatsApp agent integration
`docs/whatsapp-agent-integration.patch` (also a branch `feat/message-classifier` in the agent repo, not merged) adds: a safe classifier client (2 s timeout, falls back to current behaviour), a `message_tags` table, intent/mood chips in the dashboard inbox, and auto-flagging of confidently angry customers into a high-priority escalation with one apology and a kill switch. The agent's own suite passes with it (225 tests, 16 new). See `docs/whatsapp-agent-PR.md`.

## Repository map
`src/ruc/` normalizer, augmentations, language tagging, strict-JSON parser, data/ (public loaders, dedupe, group split, leakage), gen/ (LLM clients with cache/resume/backoff, scenarios, templates), human/ (cards, PII check, kappa, labeling store), models/ (TF-IDF, encoder, LoRA, prompting), eval/ (metrics, CIs, ablation, errors, ship rule, report), explain/, serve/ (backends, FastAPI). `tools/` Gradio collection and labeling apps. `scripts/` entry points. `notebooks/` EDA and Kaggle training. `space/` the demo.

## Tests
CPU-only, no GPU, no internet: normalizer, augmentations, split and leakage (including a deliberately leaky fixture that must fail), dedupe, JSON parsing, metrics, ablation rule, generation cache/resume/quota with a fake client, human-set tooling, encoder and LoRA training on tiny random models, integrated gradients completeness, ONNX export parity, API. GitHub Actions runs ruff and pytest on Python 3.11 (heavy-dependency tests skip when torch is absent).

## What I would improve next
1. **More real messages** (a few hundred from the actual business, with consent). The biggest finding is the gap between LLM-written training text and real typing; only real data closes it.
2. **More, and more varied, Urdu-script and plain neutral-style training data**: Urdu script (intent macro-F1 0.55) and neutral-vs-happy mood confusion are the two largest fixable errors.
3. **Second annotator on the whole test set** and a mood scale agreed with the shop owner (what counts as "angry" is a business decision); the human-written slice is only 52 messages.
4. **Make the angry flag precise before enabling it:** the small encoder has 0.58 precision on `angry`. Tune the threshold on real chats, or confirm with the hosted LLM (0.97 precision) before handing a chat to staff.
5. **A stronger fine-tuned model**: use the prompted LLM's answers on unlabeled real messages as extra training data (distillation); try Qwen3-1.7B and mixing real Roman Urdu text into fine-tuning; test static (calibrated) int8 quantization, which might recover the 9 points that dynamic int8 lost.
6. **Voice notes** (very common on WhatsApp): add speech-to-text in front.

## Licenses and data
Code: MIT. Data licenses and provenance: `DATA_LICENSES.md`. Labeling rules and tricky cases: `LABELS.md`. Base models: XLM-RoBERTa (MIT), Qwen2.5-1.5B-Instruct (Apache-2.0). The bakery is fictional; no real customer data is used anywhere.
