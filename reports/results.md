# Results

All numbers are on the 275-message test set: 223 AI-written and 52 human-written messages, all labeled blind by the maintainer. Read the human-written column for the honest numbers; AI-written text is easier.

## Summary (mean ± std over seeds)

Rows named `...-cpu-...` re-evaluate one saved model on this laptop's CPU (batch size 1); they are the CPU latency for the family above them, not extra models.

| Model | Seeds | Intent acc | Intent macro-F1 | Mood acc | Mood macro-F1 | Valid JSON | CPU ms/msg | Size MB | $ / 1k |
|---|---|---|---|---|---|---|---|---|---|
| encoder | 3 | 0.767 ± 0.022 | 0.771 ± 0.021 | 0.721 ± 0.023 | 0.671 ± 0.019 | 1.000 ± 0.000 | n/a | 1112.2 ± 0.0 | 0.0001 ± 0.0000 |
| groq_few-gemini-flashlite | 1 | 0.920 | 0.923 | 0.938 | 0.929 | 1.000 | n/a | n/a | 1.0580 |
| groq_zero-gemini-flashlite | 1 | 0.891 | 0.895 | 0.945 | 0.937 | 0.985 | n/a | n/a | 0.3198 |
| groq_zero-qwen27b | 1 | 0.902 | 0.903 | 0.927 | 0.877 | 1.000 | n/a | n/a | 0.3199 |
| lora | 3 | 0.736 ± 0.018 | 0.745 ± 0.015 | 0.693 ± 0.018 | 0.665 ± 0.019 | 1.000 ± 0.000 | n/a | n/a | 0.0187 ± 0.0002 |
| lora-ollama-q8-cpu | 1 | 0.775 | 0.781 | 0.767 | 0.714 | 1.000 | 3866.2 | 1646.6 | 0.0430 |
| tfidf | 3 | 0.680 ± 0.000 | 0.693 ± 0.000 | 0.687 ± 0.000 | 0.645 ± 0.000 | 1.000 ± 0.000 | 1.5 ± 0.0 | 10.3 ± 0.0 | 0.0000 ± 0.0000 |
| xlmr-onnx-fp32-cpu | 1 | 0.778 | 0.782 | 0.731 | 0.681 | 1.000 | 34.9 | 1110.1 | 0.0004 |
| xlmr-onnx-int8-cpu | 1 | 0.691 | 0.694 | 0.604 | 0.567 | 1.000 | 11.0 | 278.3 | 0.0001 |
| xlmr-onnx-int8-perchannel-cpu | 1 | 0.698 | 0.705 | 0.618 | 0.577 | 1.000 | 12.5 | 855.9 | 0.0001 |
| xlmr-torch-fp32-cpu | 1 | 0.778 | 0.782 | 0.731 | 0.681 | 1.000 | 53.0 | 1129.3 | 0.0006 |

## Intent macro-F1 by language (n = messages)

| Model | english (n) | roman_urdu (n) | urdu_script (n) | mixed (n) |
|---|---|---|---|---|
| encoder | 0.846 ± 0.034 (81) | 0.684 ± 0.024 (91) | 0.549 ± 0.060 (53) | 0.938 ± 0.021 (50) |
| groq_few-gemini-flashlite | 0.925 (81) | 0.850 (91) | 0.959 (53) | 0.990 (50) |
| groq_zero-gemini-flashlite | 0.904 (81) | 0.819 (91) | 0.918 (53) | 0.977 (50) |
| groq_zero-qwen27b | 0.890 (81) | 0.823 (91) | 0.936 (53) | 0.985 (50) |
| lora | 0.850 ± 0.012 (81) | 0.659 ± 0.009 (91) | 0.468 ± 0.045 (53) | 0.878 ± 0.013 (50) |
| lora-ollama-q8-cpu | 0.850 (81) | 0.724 (91) | 0.547 (53) | 0.949 (50) |
| tfidf | 0.760 ± 0.000 (81) | 0.665 ± 0.000 (91) | 0.294 ± 0.000 (53) | 0.787 ± 0.000 (50) |
| xlmr-onnx-fp32-cpu | 0.823 (81) | 0.706 (91) | 0.593 (53) | 0.961 (50) |
| xlmr-onnx-int8-cpu | 0.756 (81) | 0.603 (91) | 0.514 (53) | 0.805 (50) |
| xlmr-onnx-int8-perchannel-cpu | 0.752 (81) | 0.651 (91) | 0.524 (53) | 0.775 (50) |
| xlmr-torch-fp32-cpu | 0.823 (81) | 0.706 (91) | 0.593 (53) | 0.961 (50) |

## Mood macro-F1 by language

| Model | english (n) | roman_urdu (n) | urdu_script (n) | mixed (n) |
|---|---|---|---|---|
| encoder | 0.676 ± 0.030 (81) | 0.650 ± 0.023 (91) | 0.593 ± 0.108 (53) | 0.652 ± 0.042 (50) |
| groq_few-gemini-flashlite | 0.912 (81) | 0.930 (91) | 0.933 (53) | 0.922 (50) |
| groq_zero-gemini-flashlite | 0.952 (81) | 0.934 (91) | 0.899 (53) | 0.922 (50) |
| groq_zero-qwen27b | 0.877 (81) | 0.851 (91) | 0.877 (53) | 0.922 (50) |
| lora | 0.701 ± 0.010 (81) | 0.655 ± 0.029 (91) | 0.598 ± 0.032 (53) | 0.586 ± 0.053 (50) |
| lora-ollama-q8-cpu | 0.776 (81) | 0.654 (91) | 0.684 (53) | 0.624 (50) |
| tfidf | 0.642 ± 0.000 (81) | 0.719 ± 0.000 (91) | 0.535 ± 0.000 (53) | 0.603 ± 0.000 (50) |
| xlmr-onnx-fp32-cpu | 0.676 (81) | 0.625 (91) | 0.696 (53) | 0.698 (50) |
| xlmr-onnx-int8-cpu | 0.587 (81) | 0.514 (91) | 0.559 (53) | 0.560 (50) |
| xlmr-onnx-int8-perchannel-cpu | 0.591 (81) | 0.527 (91) | 0.567 (53) | 0.588 (50) |
| xlmr-torch-fp32-cpu | 0.676 (81) | 0.625 (91) | 0.696 (53) | 0.698 (50) |

## Human-written vs AI-written test messages

| Model | ai_written intent F1 / mood F1 (n) | human intent F1 / mood F1 (n) |
|---|---|---|
| encoder | 0.805 ± 0.021 / 0.640 ± 0.025 (223) | 0.607 ± 0.020 / 0.759 ± 0.011 (52) |
| groq_few-gemini-flashlite | 0.937 / 0.946 (223) | 0.850 / 0.863 (52) |
| groq_zero-gemini-flashlite | 0.929 / 0.965 (223) | 0.748 / 0.825 (52) |
| groq_zero-qwen27b | 0.912 / 0.892 (223) | 0.836 / 0.808 (52) |
| lora | 0.769 ± 0.010 / 0.652 ± 0.025 (223) | 0.642 ± 0.033 / 0.688 ± 0.002 (52) |
| lora-ollama-q8-cpu | 0.798 / 0.708 (223) | 0.696 / 0.684 (52) |
| tfidf | 0.709 ± 0.000 / 0.647 ± 0.000 (223) | 0.621 ± 0.000 / 0.572 ± 0.000 (52) |
| xlmr-onnx-fp32-cpu | 0.819 / 0.651 (223) | 0.600 / 0.749 (52) |
| xlmr-onnx-int8-cpu | 0.713 / 0.511 (223) | 0.596 / 0.722 (52) |
| xlmr-onnx-int8-perchannel-cpu | 0.727 / 0.521 (223) | 0.594 / 0.733 (52) |
| xlmr-torch-fp32-cpu | 0.819 / 0.651 (223) | 0.600 / 0.749 (52) |

## Ship decision

Rule (fixed in PLAN.md): best mean macro-F1 among models under 100 ms CPU/message; ties go to the smaller model.

Candidates (score = mean of intent and mood macro-F1, averaged over seeds; latency from the CPU benchmark rows):

- groq_few-gemini-flashlite: score 0.926, CPU n/a
- groq_zero-gemini-flashlite: score 0.916, CPU n/a
- groq_zero-qwen27b: score 0.890, CPU n/a
- encoder: score 0.721, CPU 53 ms
- lora: score 0.705, CPU 3866 ms
- tfidf: score 0.669, CPU 1 ms

**Winner: encoder** (highest score among eligible (0.721)).

- excluded groq_few-gemini-flashlite: no CPU latency measured (hosted API or not benchmarked)
- excluded groq_zero-gemini-flashlite: no CPU latency measured (hosted API or not benchmarked)
- excluded groq_zero-qwen27b: no CPU latency measured (hosted API or not benchmarked)
- excluded lora: 3866 ms exceeds the 100 ms budget

### Error analysis: encoder (xlmr-torch-fp32-cpu-s42)

120 of 275 messages have a wrong intent or mood (43.6%).

| Cause (first matching rule) | Errors |
|---|---|
| mood_only | 59 |
| other | 30 |
| multi_intent | 14 |
| urdu_script | 13 |
| sarcasm | 2 |
| very_short | 2 |

Most common confusions:

- mood: neutral -> happy: 19
- mood: unhappy -> neutral: 14
- intent: other -> price_or_menu: 12
- mood: neutral -> angry: 10
- mood: happy -> neutral: 8
- mood: unhappy -> angry: 7
- intent: delivery_or_area -> order: 6
- mood: neutral -> unhappy: 5
- mood: angry -> unhappy: 4
- intent: complaint -> custom_cake: 4

**mood_only**

- `yes confirm kar do`: gold order/neutral, predicted order/happy
- `cancel the croissants and keep the rest`: gold order/neutral, predicted order/happy
- `ماشاءاللہ پچھلا کیک بہت پسند آیا، دوبارہ وہی بھیج دیں`: gold order/happy, predicted order/neutral
- `pls add candles aur knife bhi`: gold order/neutral, predicted order/happy

**other**

- `haan ji theek hai, cash pe bhej dein`: gold order/neutral, predicted payment/angry
- `address change kar do, ab Block 7 Gulshan bhej dena`: gold delivery_or_area/neutral, predicted order/neutral
- `bhai order cancel karo mera, 2 ghante se koi jawab nahi de rahe`: gold order/angry, predicted order_status/angry
- `Gulshan wali branch kitne baje tak khuli hai`: gold other/neutral, predicted price_or_menu/neutral

**multi_intent**

- `order de raha hun lekin dar hai wapis late na ho jaye`: gold order/unhappy, predicted order_status/unhappy
- `میرا آرڈر کہاں ہے؟`: gold order_status/neutral, predicted price_or_menu/neutral
- `آرڈر کہاں ہے!!! کب سے انتظار کر رہا ہوں`: gold order_status/angry, predicted price_or_menu/angry
- `شادی کا کیک چاہیے، پانچ دن بعد`: gold custom_cake/neutral, predicted order/neutral

**urdu_script**

- `کتنے بجے تک کھلے ہیں آج؟`: gold other/neutral, predicted price_or_menu/neutral
- `ڈیلیوری چارجز کتنے ہیں؟`: gold delivery_or_area/neutral, predicted price_or_menu/neutral
- `کیا میں کسی اور کے ایڈریس پر کیک بھیج سکتا ہوں؟`: gold delivery_or_area/neutral, predicted payment/neutral
- `شکریہ، کیا کل ڈیلیوری ہو جائے گی؟`: gold delivery_or_area/neutral, predicted order/neutral

**sarcasm**

- `thanks for nothing`: gold complaint/angry, predicted greeting_or_thanks/unhappy
- `wah shukriya bohat shukriya, ab bas kar do`: gold complaint/angry, predicted greeting_or_thanks/angry

**very_short**

- `ok`: gold other/neutral, predicted greeting_or_thanks/neutral
- `theek hai`: gold other/neutral, predicted greeting_or_thanks/neutral
