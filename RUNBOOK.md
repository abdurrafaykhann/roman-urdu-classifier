# Runbook: what is left, in order

Everything below needs an account, a key, volunteers or a GPU, so it could not be done by code alone. Each step says what to run and what you get. Keys go in a local `.env` (gitignored), never in a notebook or a commit.

```
GROQ_API_KEY=...
GEMINI_API_KEY=...
HF_TOKEN=...        # write token, only needed for push_to_hub.py
WANDB_API_KEY=...   # optional; without it runs are logged locally in runs/<name>/log.jsonl
```

## 1. Training data from LLMs (about 1-2 hours of free-tier calls)
```bash
python scripts/generate.py --provider groq --per-cell 3 --max-calls 250     # about 10k messages in total over a few days
python scripts/generate.py --provider gemini --per-cell 3 --max-calls 250
python scripts/build_splits.py            # dedupe, group split, leakage check, reports/splits.md
```
Free-tier limits change. Calls are cached in `data/cache/` and resumable: if you hit a daily limit the script stops cleanly and the next run continues. Spot-check about 200 generated rows yourself and note how many labels are wrong; that is the label-noise estimate for the README.

## 2. The test and dev sets (the most important step)

An AI assistant wrote about 280 messages (`python scripts/add_ai_written.py`, already run; marked `source=ai_written`). You label them blind, and add about 50 messages of your own with the collection app so the human-written slice exists. Results are reported for both.
```bash
python scripts/make_cards.py                       # data/human/cards.csv, or let volunteers use the app:
pip install -e .[app]
python tools/collect_app.py --share                # send the link to 5-10 friends/family; about 60 cards each
python tools/label_app.py --annotator me           # blind labeling, saved after every click
python scripts/finalize_human.py --primary me --pick-second 100      # ids for a second annotator
python tools/label_app.py --annotator friend --subset data/human/second_pass_ids.txt
python scripts/finalize_human.py --primary me --second friend        # test.jsonl (about 80%), dev.jsonl, kappa, class floors
python scripts/build_splits.py                     # again: removes training rows that resemble human rows
```
Check `reports/human_sets.json` for `floor_shortfalls_test`: classes with too few test messages. Hand out more cards for those. Volunteers are told their messages become public.

## 3. Baseline and Groq (no GPU)
```bash
python scripts/eval.py --model tfidf --seed 13       # repeat for 42 and 2026
python scripts/eval.py --model groq_zero
python scripts/eval.py --model groq_few   # Groq free tier: 200k tokens/day per model; this needs ~630k, so use Gemini after its daily reset:
python scripts/eval.py --model groq_few --llm gemini --llm-model gemini-3.1-flash-lite --tag gemini-flashlite --min-interval 3
python scripts/ablation_tfidf.py
```

## 4. GPU training on Kaggle (free T4, Internet on, phone-verified account)
1. Upload `data/processed/`, `data/human/` and `data/interim/public_uci.jsonl` as a Kaggle dataset `ruc-data`, and this repo as `ruc-code`.
2. Run `notebooks/kaggle_train_encoder.ipynb` (3 seeds, then the augmentation ablation) and `notebooks/kaggle_train_lora.ipynb` (3 seeds, then merge).
3. Download the output zips into the repo root. Time per run is an estimate until measured: encoder 10-20 min, LoRA 30-60 min.

## 5. Report and ship decision
```bash
python scripts/make_report.py        # reports/results.md; paste the table into README.md
python scripts/export_onnx.py --checkpoint checkpoints/encoder-s13 --out onnx/encoder
bash scripts/export_gguf.sh checkpoints/lora-s13
python scripts/bench_cpu.py --encoder checkpoints/encoder-s13 --onnx onnx/encoder --ollama sweetcrumbs-classifier
```

## 6. Publish
```bash
python scripts/push_to_hub.py --user <hf-username> --checkpoint checkpoints/encoder-s13 --model-dir onnx/encoder --dry-run
python scripts/push_to_hub.py --user <hf-username> --checkpoint checkpoints/encoder-s13 --model-dir onnx/encoder
```
Then fill the three links in README.md.

## 7. Connect the WhatsApp agent
In the agent repo: `git merge feat/message-classifier` (or `git am docs/whatsapp-agent-integration.patch`), set `CLASSIFIER_URL`, `CLASSIFIER_API_KEY`, run the classifier service (`uvicorn ... --factory`, see README). Start with `ANGRY_AUTOFLAG=0` for a few days to watch the tags, then switch it on.

## Status after the first Kaggle runs (done)
Encoder and LoRA (3 seeds each) and the encoder ablation are in `runs/`; seed 42 was chosen on the dev set (`reports/seed_selection.md`); ONNX fp32 was exported and benchmarked on CPU (`reports/quantization.md`). GGUF Q8_0 + Ollama done and evaluated on CPU (README, Offline with Ollama). Few-shot done (Gemini 3.1-flash-lite). Still open: Hugging Face publishing (step 6).
