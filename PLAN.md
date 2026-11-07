# PLAN: Roman Urdu Customer Message Classifier

Status: **draft, waiting for your OK.** No code has been written. Section 11 lists the decisions I need from you.

A fine-tuned small model that reads a WhatsApp message sent to Sweet Crumbs Bakery and predicts `intent` (9 classes) and `mood` (4 classes). It has to cope with English, Roman Urdu, Urdu script and code-mixed text. It plugs into the existing `whatsapp-agent` project so the admin dashboard can show tags and auto-flag angry customers.

Things I checked in this folder:
- `whatsapp-agent/data/sweet-crumbs-bakery-demo.md` exists. It gives me the business facts (menu, zones, policies, 35 test cases, the escalation rules) and I will use it to ground the data generator.
- The agent already has `app/handoff.py` (take-over, escalations with priority), `app/admin.py` (conversations/escalations endpoints) and a Vite dashboard in `dashboard/`. The integration in milestone 7 attaches to those.
- This machine has an **NVIDIA MX550 with 2 GB VRAM**. That is not enough to train anything here, so all training runs on Kaggle/Colab free GPUs. Local work (data pipeline, tests, API, TF-IDF baseline) runs on CPU.

---

## 1. Repository layout

New repo at `portfolio-projects/roman-urdu-classifier/`, separate from `whatsapp-agent`.

```
roman-urdu-classifier/
  PLAN.md  LABELS.md  README.md  DATA_LICENSES.md
  pyproject.toml  requirements.txt  requirements-train.txt   # pinned
  src/ruc/
    labels.py            # label sets, schema, JSON parsing/validation
    lang.py              # script + language-bucket detection
    normalize.py         # Roman Urdu spelling normalizer
    augment.py           # augmentation functions (seeded, pure)
    data/                # loaders, dedupe, splits, leakage check
    gen/                 # LLM data generation (Groq/Gemini), cache, resume
    models/              # tfidf.py, encoder.py, llm_lora.py, groq_zero_few.py
    eval/                # metrics, per-language, bootstrap CIs, latency, cost
    explain/             # integrated gradients, word-level aggregation
    serve/               # FastAPI app
  scripts/               # CLI entry points (gen, build_splits, train_*, eval_*)
  notebooks/             # 01_eda, 02_results (thin, import from src/)
  tools/label_app.py     # Gradio labeling app
  space/                 # HF Space (Gradio) app
  configs/               # one YAML per run (seed, hyperparameters)
  data/{raw,interim,processed}/   # raw and processed data are gitignored; small samples and hashes are committed
  tests/  .github/workflows/ci.yml
```

---

## 2. Datasets and licenses

Public datasets are used for two things only: the mood task (sentiment-like signal) and real Roman Urdu spelling variation. Almost no public data has bakery intents, so **intent training data is mostly generated**.

Candidate sources. I am working from memory, so **every license is verified against the source page in milestone 1 and recorded in `DATA_LICENSES.md`. Anything unclear is skipped.**

| Candidate | Use | License (to verify) |
|---|---|---|
| UCI "Roman Urdu Data Set" (sentiment, ~20k) | mood auxiliary data, spelling-variant mining | I believe CC BY 4.0. Verify. |
| Hugging Face Roman Urdu / Urdu sentiment and offensive-language sets | mood auxiliary data, anger/rudeness signal | varies per dataset; verify each |
| Urdu-script sentiment sets (e.g. UrduSentiment-style HF datasets) | Urdu-script mood signal | varies; verify |
| Kaggle Roman Urdu sentiment/tweets sets | only if the license is explicit | many have none stated, so likely skipped |

Rules: no scraping. Keep the license, URL and download date next to each file. Public data is never put in the test set.

Generated data: produced with Groq (Llama 3.3 70B class model) and Gemini free tier. Output terms are checked in M1 and noted in the dataset card. Generation prompts are grounded in the bakery facts (menu, zones, policies), not in any real customer data. **No real customer chats are used anywhere.**

---

## 3. Label definitions

Full rules and 5 examples per label in English / Roman Urdu / Urdu script go in **LABELS.md** (written in M1, you review it before any labeling happens). Summary:

**Intent** (what the customer wants from this message; one label):
| Label | Short definition |
|---|---|
| order | wants to buy or arrange something standard: items, quantity, pickup/delivery details, confirming "yes" to an order summary, changing or cancelling an order |
| price_or_menu | asks what exists, prices, sizes, stock, deals, ingredients, allergens, halal, timings, branches |
| delivery_or_area | asks if an area is served, delivery fee, minimum order, delivery time, scheduling a delivery |
| order_status | asks where an existing order is, ETA, refund status |
| complaint | reports a problem: damaged, wrong, missing, late, stale, rude rider, illness, refund demand |
| custom_cake | theme/fondant/photo/tiered/wedding cake requests and custom quotes |
| payment | how to pay, account numbers, advance, payment sent, card/COD questions |
| greeting_or_thanks | greeting, thanks, bye, "ok" with nothing else |
| other | off-topic, jobs, franchise, classes, bot/human questions, prompt injection, unreadable |

**Mood** (the customer's tone in this message; independent of intent):
`happy` (warm, grateful, excited), `neutral` (matter-of-fact, no emotion), `unhappy` (disappointed, worried or politely upset), `angry` (hostile, shouting, insults, threats, heavy sarcasm with hostility).

Precedence rules I will write down in LABELS.md (to be confirmed by you), because these are the places where labels get inconsistent:
1. Multi-intent message: pick the intent that needs action first; complaint beats everything except an explicit order/cancel instruction.
2. Polite complaint ("thori late ho gayi, koi baat nahi") is `complaint` + `unhappy`, not `neutral`.
3. Angry status check ("kahan hai mera order!!! 2 ghante ho gaye") is `order_status` + `angry`. Intent follows the request, mood follows the tone.
4. Sarcasm ("wah bhai wah, kya service hai 👏", said after a bad experience) is `unhappy` or `angry` by hostility; a sarcastic compliment is never `happy`.
5. Emoji and caps count as evidence, but one 😡 on a neutral sentence is not enough on its own.
6. `greeting_or_thanks` messages are `happy` only if clearly warm ("bohat shukriya, cake zabardast tha ❤️"), else `neutral`.

---

## 4. Data pipeline

```mermaid
flowchart LR
  A[Public data<br/>license checked] --> D[Normalize + language tag]
  B[LLM generation<br/>Groq / Gemini<br/>cache + resume] --> D
  D --> E[Exact + near-dup removal<br/>MinHash / char n-gram Jaccard]
  E --> F[Group-aware split<br/>by scenario id]
  F --> G[Leakage check<br/>train / val / dev / test]
  H[Human-written messages<br/>you label in Gradio] --> T[(TEST + DEV-REAL<br/>human only)]
  G --> TR[(train / val)]
  TR --> AUG[Augmentation, train only]
  TR --> M[4 models]
  T --> M
```

**Generation.**
- A scenario grid: intent × mood × language bucket × style (short, long, typos, slang, polite, rude, sarcastic, mixed) × topic hook from the bakery doc. Each scenario has a `scenario_id`.
- Each API call asks for ~15-20 messages as strict JSON with the target labels given, so ~12k messages is ~700 calls. Calls are sequential with a configurable delay, exponential backoff on 429, an on-disk cache keyed by (prompt hash, model), and a resume file, so a crash or a daily-limit stop loses nothing. Provider limits are read from config, not hard-coded, because free-tier numbers change.
- The generated labels are *requested* labels, not ground truth. A cheap validation pass (a second prompt or the baseline model) flags disagreements, and I sample ~200 for you to spot-check so we can estimate synthetic label noise.
- Target: ~10-12k generated messages, language mix roughly 30% Roman Urdu, 25% English, 15% Urdu script, 30% code-mixed (this mirrors Karachi WhatsApp; the test set decides the real mix).

**Splits.**
- Group-aware split by `scenario_id` so paraphrases of one scenario never straddle train/val.
- Near-duplicate removal on a normalized form (lowercase, normalizer applied, punctuation stripped) with MinHash on char 4-grams; threshold tuned on a sample and logged.
- Leakage check is a test: no exact match, no near-dup above threshold, and no shared scenario between train/val/dev/test. It also runs a "test message vs train nearest neighbour" report.
- Class balance table (intent × mood × language) is printed and saved for every split.

**Test and dev sets (human only).**
- ~400 test + ~100 dev-real messages, **written by people, not by an LLM**. Dev-real exists so I can tune on something real without touching the test set.
- Sourcing options are decision D2. The labeling app (`tools/label_app.py`, Gradio) shows one message at a time, **blind (no model pre-label, to avoid anchoring)**, with buttons for intent, mood and language bucket plus a "fix text" box and a skip. It saves to a JSONL after every click and resumes.
- A second pass on ~100 messages by another person gives Cohen's kappa for each task, so the README can say how noisy the labels are.
- The test set is built to guarantee a floor per class (at least ~25 for intents, ~30 for angry/happy, via targeted collection prompts such as "write a rude message about a late cake"). That means the test distribution is not the real-world distribution; I report both macro metrics and the class counts.
- Test and dev text never go into any generation prompt, few-shot prompt or training file. The Groq few-shot examples are taken from train only.

---

## 5. Augmentation and normalizer (with ablation)

**Normalizer** (`normalize.py`): lowercase; Unicode NFKC; strip tatweel and Arabic diacritics; unify Urdu/Arabic character variants (ی/ي, ک/ك, ہ/ه); collapse repeated letters (`kyaaaa` -> `kya`); map spelling variants through a hand-built table and rules: `nahi/nai/nhi/nahin/nahee -> nahi`, `kya/kia/kiya? -> kya`, `hai/he/hy/hay -> hai`, `chahiye/chaiye/chahiyay/chahye -> chahiye`, `kitna/ketna`, `aap/ap`, `mera/meraa`, `bhej/bhaij`, plus digit and number-word handling. The table is mined from the public Roman Urdu data (frequency of variants) and reviewed by you. It must never change Urdu-script or English content in a harmful way (tested).

**Augmentations** (`augment.py`, all seeded and pure, applied to train only):
1. spelling-variant substitution (inverse of the normalizer: pick a random variant)
2. dropped vowels ("chahiye" -> "chhye", "mujhe" -> "mjhe")
3. random character typos (swap/delete/insert/neighbor key)
4. English-Urdu code switching (swap known words for their counterpart: "cake" <-> "kek", "order" <-> "آرڈر", "price" <-> "qeemat")
5. emoji and punctuation noise (add or remove a mood-consistent emoji, "!!!", caps)

**Ablation design** (reported in the README): same model, same seeds, train on base, base+each single augmentation, base+all; and normalizer on/off at inference *and* training. Cheap models (TF-IDF) run the full grid with 5 seeds; the encoder runs base, best single, all and normalizer on/off with 3 seeds. Metric: macro F1 on test and on dev-real, with mean ± std and paired bootstrap CIs. "Helped" means the gain is larger than the seed noise, otherwise I say it did not help.

---

## 6. The four model approaches

All evaluated on the same test set with the same metrics code. Seeds fixed (`random`, `numpy`, `torch`, dataloader generators); 3 seeds for the main models (seeds 13, 42, 2026).

| # | Model | Details | Free-GPU fit |
|---|---|---|---|
| 1 | **Baseline**: TF-IDF char n-grams (2-5, `char_wb`) + word 1-2-grams, logistic regression, one model per task | CPU only. Class-weighted. C and n-gram range tuned on val. | Local CPU, seconds |
| 2 | **Encoder**: `xlm-roberta-base` (278M, MIT) with a shared encoder and two heads (intent, mood); loss = CE_intent + CE_mood | fp16, max length 64, batch 32, lr 2e-5, 4-5 epochs, early stopping on val macro F1. Optional smaller alternative `multilingual-e5-small` (118M) / `mdeberta-v3-base` if XLM-R underperforms on Roman Urdu. | Kaggle T4 16 GB: peak ~5-7 GB; est. 10-20 min per run on ~12k messages. Estimates, measured in M3. |
| 3 | **LLM + LoRA/QLoRA**: output is strict JSON `{"intent": "...", "mood": "..."}` | Base model: see D4. 4-bit NF4 QLoRA via PEFT + TRL, r=16, alpha=32, all linear layers, max seq 128, batch 16 (grad-accum), lr 2e-4, 2 epochs, loss on completion only. Constrained decoding (or strict parse + retry-free fallback to "other/neutral" counted as a failure) so JSON validity is a reported metric. | Kaggle T4: ~7-10 GB; est. 30-60 min per run. Measured in M4. |
| 4 | **Groq zero-shot and few-shot** | Prompt with the label guide; few-shot uses ~3 examples per intent from train (fixed, versioned). JSON mode, temperature 0, model id read from config. | No GPU; 400 test messages × 2 prompts is well inside free limits. |

**Why Qwen for the LLM (recommendation, D4):** Qwen2.5-1.5B-Instruct (Apache-2.0) or Qwen3-1.7B (Apache-2.0). Both are permissive, have broad multilingual pretraining and have first-class GGUF/llama.cpp/Ollama support. Llama 3.2 1B/3B uses a community license and Gemma has its own terms, and Qwen2.5-3B is *not* Apache (research license), so I avoid those for a public portfolio model. Honest risk: tiny models are weak on Urdu script and noisy Roman Urdu; that is exactly what the per-language table will show.

Experiment tracking: every run logs config, git hash, seed, data hash, metrics and the confusion matrix to W&B (free) with offline mode as a fallback (D5). Training runs on Kaggle/Colab notebooks that are thin wrappers around `scripts/train_*.py` (the repo is pip-installed in the notebook), and finished checkpoints/metrics are downloaded back.

---

## 7. Evaluation plan

Same code for every model (`ruc.eval`), tested on tiny fixtures.

- Accuracy and **macro F1 per task** (macro F1 is the headline because classes are imbalanced), per-class precision/recall/F1, confusion matrices (saved as PNG + CSV).
- **By language bucket**: English / Roman Urdu / Urdu script / mixed (language tag on test comes from the labeling app, not from my heuristic).
- **Bootstrap 95% CIs** on the test set (n≈400 means differences of a few points are noise; I will say so in the README rather than over-claim).
- **Seeds**: models 1-3 run with 3 seeds, mean ± std. Groq is deterministic enough at temperature 0 and is run once, then re-run once to show its variability.
- **Latency per message on CPU**: single-message, batch 1, warmed up, median and p95 over the test set, with the CPU model, thread count and runtime named. Measured on this laptop's CPU and, for the HF Space, on the Space's CPU.
- **Model size** (disk, params), **cost per 1,000 messages**: self-hosted models = CPU-seconds × a stated hourly price (clearly labeled as an estimate); Groq = tokens × the published price, or "free tier, $0 but rate-limited" with the paid-tier price also shown.
- Extra columns: JSON validity rate for the LLM models; the 2-task "both correct" exact-match rate; agreement with human labels on the second-annotator subset as a ceiling.
- **Error analysis**: collect all test failures, cluster them (by hand-defined causes such as sarcasm, multi-intent, polite complaint, Urdu-script spelling, typos, label noise, out-of-domain), show 3-5 examples per cluster with the gold and predicted labels, and say which causes are fixable by data and which are label ambiguity.
- **Model choice** is decided by a written rule before I look at the numbers: highest mean macro F1 (intent and mood averaged) among models within a CPU latency budget (D6), with ties broken by size and explainability. The README states the choice and the reasons.

---

## 8. Explainability

Plan: for an encoder model, **Integrated Gradients (Captum) on the input embeddings**, aggregated from sub-tokens to words, with a convergence check (completeness delta) and a baseline of PAD/mask tokens. Reasons: gradients are cheap on CPU (~20-50 steps × 64 tokens ≈ 1-2 s), theoretically grounded and faithful to this model, unlike raw attention weights which are known to be unreliable as explanations. SHAP is the fallback for the TF-IDF baseline (linear coefficients are exact there). A sanity check compares IG against occlusion (drop each word, measure the probability drop) on a sample and reports the rank correlation. Explanations are computed for the predicted class of each task, shown as colored highlights in the Space.

If the LLM wins and ships, explanations become occlusion-based on the JSON label probabilities, which is slower; that is one more reason the encoder is the likely ship candidate. The decision still follows the measured numbers.

---

## 9. Deployment plan

1. **Hugging Face Hub**: model repo with weights, tokenizer, `config`, a model card (intended use, out-of-scope use, languages, training data, evaluation with per-language numbers, limitations, biases such as synthetic-data style and Karachi-specific vocabulary, ethical notes) and a dataset repo with a dataset card (generation method, licenses of components, class balance, the human-written test set with a "do not train on this" notice).
2. **HF Space (Gradio, free CPU)**: text box, intent + mood with confidence bars, highlighted words (IG), example buttons in all four language buckets, an "angry -> would flag for human" badge. Loads the quantized ONNX/int8 or plain PyTorch model, whichever fits the latency budget.
3. **Quantized + Ollama**: GGUF (Q4_K_M and Q8_0) of the fine-tuned LLM, with a `Modelfile`, `ollama create` / `ollama run` commands and a speed comparison (tokens/s, latency per message, RAM) against the encoder (PyTorch fp32 vs ONNX int8) on CPU. **Caveat:** Ollama can only run the LLM, not an XLM-R classifier. If the encoder is the shipped model, the Ollama artifact is the LoRA-merged LLM as the offline "generative" alternative, and the README says so.
4. **FastAPI** `POST /classify` (`{"text": ...}` -> intent, mood, confidences, optional `explain=true`), `GET /health`, batch endpoint, input length/size limits. Dockerfile for local run.
5. **WhatsApp agent integration** (milestone 7), prepared as a branch plus a patch/PR description in `whatsapp-agent`, *not merged by me*: 
   - a `classifier` client module with a timeout and a safe fallback (if the service is down, behaviour is unchanged);
   - store `intent`, `mood`, `confidence` on each inbound message/conversation (Alembic migration);
   - extend `/admin/conversations` and `/admin/escalations` responses with the tags;
   - dashboard chips for intent and mood in the conversation list and detail view;
   - auto-flag: `mood == angry` with confidence above a threshold calls the existing escalation path (`_escalate`, priority `high`, reason "angry customer (classifier)"), so staff take over via the existing handoff flow; threshold tuned on dev-real to a target precision, and a kill switch env var;
   - tests for the client, the flagging rule and the API fields. I need to look at the models and dashboard source more closely in that milestone; the PR is checked against the agent's existing test suite.

---

## 10. Tests, CI, risks, milestones

**Tests (pytest, no GPU, no internet):** normalizer (variants, idempotence, Urdu script untouched, empty/emoji input), each augmentation (seeded determinism, label preservation, length bounds, no crash on odd input), dataset split (group-awareness, stratification, reproducibility), leakage check (it must *fail* on a deliberately leaky fixture), dedupe, JSON output parsing (valid, truncated, extra text, wrong labels, repeated keys), metrics and per-language reports on fixtures, generation cache/resume with a mocked client, and API (`TestClient` with a stub model or a tiny randomly initialized encoder). Real-model tests are marked `@pytest.mark.slow` and skipped in CI. GitHub Actions runs ruff + pytest on Python 3.11 with CPU-only pinned requirements.

**Risks**
| Risk | Mitigation |
|---|---|
| Synthetic-to-real gap: models do great on val, worse on human test | Human dev-real/test; report val and test separately; vary generation styles; the gap itself is a finding |
| LLM-generated Urdu/Roman Urdu is unnatural or label-noisy | Spot-check sample + noise estimate; mix in public real text for mood; second annotator on test |
| Test set small (n≈400), so differences are noisy | Bootstrap CIs, 3 seeds, say "not significant" when true |
| Rare classes (angry, custom_cake, payment) have few test examples | Targeted collection for a floor per class |
| Free GPU quotas (Kaggle ~30 h/week, session limits) or interruptions | Checkpoint every epoch, resume support, small runs, budget below |
| Groq/Gemini free-tier rate limits, daily caps, model deprecations | Config-driven model ids and limits, cache, resume, delays |
| Label ambiguity (multi-intent, sarcasm) caps accuracy | LABELS.md precedence rules, report kappa as a ceiling |
| Label leakage or near-dup leakage inflates scores | Group split + automated leakage test + NN report |
| Licenses (datasets, generator output, base models) | `DATA_LICENSES.md`, skip unclear ones, permissive base models only |
| Privacy: any real customer text | None used; test writers are told not to include real names/numbers; a PII scrub check on the test file |
| Auto-flagging angry customers wrongly or missing them | Threshold from dev-real precision/recall, human stays in the loop, kill switch |
| Windows + Python 3.13 locally vs training env | Pinned requirements; CI on 3.11; training only on Kaggle/Colab |

**Free-GPU budget (estimates, replaced by measurements):** encoder 3 seeds + ablation ≈ 12-15 runs × ~15 min ≈ 3-4 GPU-hours; LoRA 3 seeds ≈ 3 × ~45 min ≈ 2.5 GPU-hours; plus debugging margin, ≈ 10-12 GPU-hours total, which is inside one Kaggle week.

**Milestones** (each ends runnable, with tests and numbers, and one clean commit):

| # | Milestone | Runnable result | Numbers |
|---|---|---|---|
| M0 | Repo scaffold: pyproject, pinned requirements, CI, `labels.py`, `lang.py`, JSON parser + tests | `pytest` green locally and in Actions | test count |
| M1 | LABELS.md (you review), DATA_LICENSES.md, public-data loaders with license metadata, EDA notebook | `python scripts/prepare_public.py` | public-data size, class and script balance per dataset |
| M2 | Normalizer + augmentation functions + tests; mined variant table | `ruc.normalize`, `ruc.augment` CLI demos | variant coverage on public data |
| M3 | Generation pipeline with cache/resume (mocked-API tests), dedupe, group splits, leakage check; first ~3k generated messages | `python scripts/generate.py` then `build_splits.py` | split sizes, class balance per split, dup rates, noise estimate from spot-check |
| M4 | **Labeling app** and test/dev collection; you label 400+100; second annotator on 100 | `python tools/label_app.py` | test class balance, kappa |
| M5 | Evaluation harness + baseline (TF-IDF) + Groq zero/few-shot; full generated train set | `python scripts/eval.py --model tfidf` | first results table (baseline and Groq), CIs |
| M6 | Encoder training (Kaggle notebook + script), W&B tracking, 3 seeds | trained checkpoint + metrics JSON | mean ± std, per-language, latency, size |
| M7 | Augmentation + normalizer ablation (cheap grid, then encoder) | ablation script and table | gain per augmentation with CIs |
| M8 | LoRA/QLoRA LLM, 3 seeds, JSON validity | Kaggle notebook + local CPU inference of the merged/adapter model | same metrics + JSON validity |
| M9 | Full evaluation, error analysis, ship decision, explainability (IG) | `python scripts/make_report.py` writes tables and figures | final table |
| M10 | Shipping: HF model + dataset cards, Space, ONNX int8, GGUF + Ollama, speed comparison | Space URL, `ollama run` works | speed table |
| M11 | FastAPI `/classify` + WhatsApp agent PR-ready branch | `uvicorn` run, agent branch with tests | API latency, flag precision/recall on dev-real |
| M12 | README (pitch, Mermaid, results, ablation, error analysis, links, "what I'd improve next") + final cleanup | README | n/a |

The README results table fills in progressively; M5 already produces a first version so the repo is presentable early.

---

## 11. Decisions I need from you

**D1. Repo name and location.** Proposal: `portfolio-projects/roman-urdu-classifier/` as its own git repo (`git init` in M0), separate from `whatsapp-agent`. OK?

**D2. How the human test set is sourced** (the biggest one). "Real-looking messages I review and correct myself" can be met several ways:
  - (a) *You plus 5-10 friends/family write messages* from short scenario cards (I generate the cards, **not** the messages), ~40-60 each, then you review. Truest to "not synthetic", costs people time. **Recommended.**
  - (b) *LLM drafts candidates and you rewrite/accept/correct each one.* Fast, but the text is LLM-shaped, so the test set is partly synthetic, which contradicts your rule. I would not use it for test, only as a fallback for filling rare classes if you explicitly accept that.
  - (c) *Mix: (a) for the bulk, plus a few real public Roman Urdu texts you relabel for mood.*
  Also: who is the second annotator for kappa (friend, family)?

**D3. Dev-real set.** OK to carve out ~100 human-written messages as a real dev set (in addition to the ~400 test) so I never tune on test? Recommended.

**D4. LLM for LoRA.** Qwen2.5-1.5B-Instruct (Apache-2.0, safest on Kaggle T4) vs Qwen3-1.7B (Apache-2.0, newer, a bit bigger/slower to fine-tune). I'd start with **Qwen2.5-1.5B-Instruct** and switch only if the first run is clearly poor. Fine?

**D5. Experiment tracking.** W&B (free, shareable public project, needs an account and an API key on Kaggle) vs MLflow (no account, local only, nothing to link to). Recommended: **W&B**, MLflow only as fallback.

**D6. Latency budget used for the ship decision.** Proposal: the shipped model must classify a message in under ~100 ms median on CPU (batch 1); anything slower is reported but can only be "best accuracy", not "shipped". OK, or a different number?

**D7. Accounts and keys.** I need you to create (I will not create accounts or handle secrets): a Hugging Face account/token (write), a Groq API key, a Gemini API key, a W&B key, and a Kaggle account (phone-verified for GPU/internet). They go in a local `.env` that is gitignored. Which are ready now? What is your Hugging Face username?

**D8. Language mix and dialect.** Karachi, Urdu/English code-mixing assumed (matches the demo business). Should I also include other regional flavors (Punjabi-influenced Roman Urdu, Pashto words)? Proposal: no, mention it as a limitation.

**D9. Mood on `greeting_or_thanks`/`other`.** The mood label applies to every message (e.g. a "thanks" is `happy`/`neutral`). OK, or do you prefer mood to be "neutral by default" for those?

**D10. Merging into the agent.** The agent change is prepared as a branch plus patch/PR text and **not merged**. If you want it pushed as a real GitHub PR I need the remote URL and your OK at that point (the GitHub connector in this session currently fails to authenticate, so I would use `gh` if installed).

**D11. Publishing.** The human-written test set will be public on the HF dataset repo (with a do-not-train notice) unless you tell me otherwise. Contributors are informed that their messages become public. OK?

When you reply "OK" (and answer or accept the recommendations above), I start M0.
