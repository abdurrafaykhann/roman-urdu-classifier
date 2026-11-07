# Data licenses

Rule: a source is used only if its license is stated and permits this use. If the terms are unclear, it is skipped and listed below with the reason.

## Used

| Source | License | Used for | Not used for |
|---|---|---|---|
| [UCI Roman Urdu Data Set](https://archive.ics.uci.edu/dataset/458/roman+urdu+data+set), about 20k Roman Urdu comments labeled positive / neutral / negative. License page read on 2026-11-07. | CC BY 4.0 (attribution required) | Mining Roman Urdu spelling variants; weak, auxiliary mood signal (positive->happy, neutral->neutral, negative->unhappy). There is no `angry` label in it. | Test or dev sets; intent labels (it has none). The text is general comments, not customer messages. |

Attribution: Sharf, Z. and Rahman, S. U. (2018). Roman Urdu Data Set. UCI Machine Learning Repository, CC BY 4.0.

The raw file is not committed (`data/raw/` is gitignored). `scripts/prepare_public.py --download` fetches it and writes a manifest with the file's SHA-256 to `data/interim/public_stats.json`.

## Skipped

| Source | Why |
|---|---|
| Hugging Face mirror `community-datasets/roman_urdu` | Same data as the UCI set. The mirror's license field was blank and a catalog listed "no known license", so the UCI original (CC BY 4.0) is the cited source. |
| Kaggle Roman Urdu sentiment / tweet datasets | Most state no license. Skipped unless a clear license appears. |
| Any other Urdu or Roman Urdu set | Not added in this version. New sources are added here only after the license page is read. |

## Generated data (added in M3)

Bakery-domain messages are generated with Groq and Gemini free-tier models from prompts that contain only the fictional bakery facts, never real customer data. Provider output terms are noted here when generation starts. Generated text is labeled `source: synthetic` and is never used in the test or dev sets.

## Human-written test and dev sets (M4)

Written by volunteers from scenario cards. Contributors are told the messages will be published, and are asked not to include real names, phone numbers or addresses.
