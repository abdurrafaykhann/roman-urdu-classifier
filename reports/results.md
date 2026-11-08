# Results

All numbers are on the 275-message test set: 223 AI-written and 52 human-written messages, all labeled blind by the maintainer. Read the human-written column for the honest numbers; AI-written text is easier.

## Summary (mean ± std over seeds)

| Model | Seeds | Intent acc | Intent macro-F1 | Mood acc | Mood macro-F1 | Valid JSON | CPU ms/msg | Size MB | $ / 1k |
|---|---|---|---|---|---|---|---|---|---|
| groq_zero-gemini-flashlite | 1 | 0.891 | 0.895 | 0.945 | 0.937 | 0.985 | n/a | n/a | 0.3198 |
| groq_zero-qwen27b | 1 | 0.902 | 0.903 | 0.927 | 0.877 | 1.000 | n/a | n/a | 0.3199 |
| tfidf | 3 | 0.680 ± 0.000 | 0.693 ± 0.000 | 0.687 ± 0.000 | 0.645 ± 0.000 | 1.000 ± 0.000 | 1.5 ± 0.0 | 10.3 ± 0.0 | 0.0000 ± 0.0000 |

## Intent macro-F1 by language (n = messages)

| Model | english (n) | roman_urdu (n) | urdu_script (n) | mixed (n) |
|---|---|---|---|---|
| groq_zero-gemini-flashlite | 0.904 (81) | 0.819 (91) | 0.918 (53) | 0.977 (50) |
| groq_zero-qwen27b | 0.890 (81) | 0.823 (91) | 0.936 (53) | 0.985 (50) |
| tfidf | 0.760 ± 0.000 (81) | 0.665 ± 0.000 (91) | 0.294 ± 0.000 (53) | 0.787 ± 0.000 (50) |

## Mood macro-F1 by language

| Model | english (n) | roman_urdu (n) | urdu_script (n) | mixed (n) |
|---|---|---|---|---|
| groq_zero-gemini-flashlite | 0.952 (81) | 0.934 (91) | 0.899 (53) | 0.922 (50) |
| groq_zero-qwen27b | 0.877 (81) | 0.851 (91) | 0.877 (53) | 0.922 (50) |
| tfidf | 0.642 ± 0.000 (81) | 0.719 ± 0.000 (91) | 0.535 ± 0.000 (53) | 0.603 ± 0.000 (50) |

## Human-written vs AI-written test messages

| Model | ai_written intent F1 / mood F1 (n) | human intent F1 / mood F1 (n) |
|---|---|---|
| groq_zero-gemini-flashlite | 0.929 / 0.965 (223) | 0.748 / 0.825 (52) |
| groq_zero-qwen27b | 0.912 / 0.892 (223) | 0.836 / 0.808 (52) |
| tfidf | 0.709 ± 0.000 / 0.647 ± 0.000 (223) | 0.621 ± 0.000 / 0.572 ± 0.000 (52) |

## Ship decision

Rule (fixed in PLAN.md): best mean macro-F1 among models under 100 ms CPU/message; ties go to the smaller model.

**Winner: tfidf** (highest score among eligible (0.669)).

- excluded groq_zero-gemini-flashlite: no CPU latency measured (hosted API or not benchmarked)
- excluded groq_zero-qwen27b: no CPU latency measured (hosted API or not benchmarked)

**Provisional.** The encoder and LoRA models have not been trained yet, so this winner is only the best of what exists and will change.

### Error analysis: tfidf

142 of 275 messages have a wrong intent or mood (51.6%).

| Cause (first matching rule) | Errors |
|---|---|
| mood_only | 54 |
| other | 39 |
| urdu_script | 27 |
| multi_intent | 18 |
| sarcasm | 2 |
| very_short | 2 |

Most common confusions:

- mood: neutral -> happy: 26
- mood: neutral -> unhappy: 13
- mood: neutral -> angry: 12
- mood: angry -> unhappy: 11
- mood: unhappy -> neutral: 11
- intent: other -> price_or_menu: 10
- intent: delivery_or_area -> order: 8
- intent: complaint -> custom_cake: 6
- intent: other -> order: 5
- intent: complaint -> greeting_or_thanks: 5

**other**

- `haan ji theek hai, cash pe bhej dein`: gold order/neutral, predicted payment/neutral
- `address change kar do, ab Block 7 Gulshan bhej dena`: gold delivery_or_area/neutral, predicted order/neutral
- `Your brownies were so good last time, send me 8 again please!`: gold order/happy, predicted price_or_menu/happy
- `Gulshan wali branch kitne baje tak khuli hai`: gold other/neutral, predicted price_or_menu/neutral

**mood_only**

- `ہمیں کل دو پاؤنڈ کا چاکلیٹ کیک چاہیے`: gold order/neutral, predicted order/happy
- `جی ہاں آرڈر کنفرم کر دیں`: gold order/neutral, predicted order/happy
- `cancel the croissants and keep the rest`: gold order/neutral, predicted order/happy
- `pickup karunga Bahadurabad se, 3 milky bread`: gold order/neutral, predicted order/angry

**multi_intent**

- `order de raha hun lekin dar hai wapis late na ho jaye`: gold order/unhappy, predicted order_status/unhappy
- `order kitni der mein ayega`: gold order_status/neutral, predicted delivery_or_area/happy
- `میرا آرڈر کہاں ہے؟`: gold order_status/neutral, predicted order/unhappy
- `میں ایک گھنٹے سے انتظار کر رہا ہوں، آرڈر کہاں ہے؟`: gold order_status/unhappy, predicted complaint/unhappy

**urdu_script**

- `ٹھیک ہے آرڈر منسوخ کریں، آپ لوگوں سے ہوتا ہی کچھ نہیں`: gold order/angry, predicted complaint/unhappy
- `کیا آج پلم کیک مل جائے گا؟`: gold price_or_menu/neutral, predicted order/neutral
- `چاکلیٹ کیک کا ریٹ کیا ہے؟`: gold price_or_menu/neutral, predicted order/happy
- `کتنے بجے تک کھلے ہیں آج؟`: gold other/neutral, predicted order/neutral

**sarcasm**

- `thanks for nothing`: gold complaint/angry, predicted greeting_or_thanks/happy
- `wah shukriya bohat shukriya, ab bas kar do`: gold complaint/angry, predicted greeting_or_thanks/angry

**very_short**

- `ok`: gold other/neutral, predicted greeting_or_thanks/neutral
- `theek hai`: gold other/neutral, predicted greeting_or_thanks/neutral
