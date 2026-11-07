# Results

**WARNING: these numbers are NOT on the human test set** (TEST (human), VAL (not the human test set)). Validation data is template/LLM-generated and much easier than real messages. Do not quote them as results.

## Summary (mean ± std over seeds)

| Model | Seeds | Intent acc | Intent macro-F1 | Mood acc | Mood macro-F1 | Valid JSON | CPU ms/msg | Size MB | $ / 1k |
|---|---|---|---|---|---|---|---|---|---|
| tfidf | 1 | 0.560 | 0.580 | 0.684 | 0.617 | 1.000 | 1.5 | 5.2 | 0.0000 |
| tfidf-nonorm | 1 | 0.747 | 0.740 | 1.000 | 1.000 | 1.000 | 3.5 | 1.1 | 0.0000 |

## Intent macro-F1 by language (n = messages)

| Model | english (n) | roman_urdu (n) | urdu_script (n) | mixed (n) |
|---|---|---|---|---|
| tfidf | 0.611 (81) | 0.526 (91) | 0.601 (53) | 0.475 (50) |
| tfidf-nonorm | 0.716 (70) | 0.574 (39) | 0.681 (33) | 0.772 (44) |

## Mood macro-F1 by language

| Model | english (n) | roman_urdu (n) | urdu_script (n) | mixed (n) |
|---|---|---|---|---|
| tfidf | 0.670 (81) | 0.583 (91) | 0.609 (53) | 0.470 (50) |
| tfidf-nonorm | 1.000 (70) | 1.000 (39) | 1.000 (33) | 1.000 (44) |

## Human-written vs AI-written test messages

| Model | ai_written intent F1 / mood F1 (n) | human intent F1 / mood F1 (n) |
|---|---|---|
| tfidf | 0.632 / 0.606 (223) | 0.369 / 0.619 (52) |
| tfidf-nonorm | n/a | n/a |

## Ship decision

Rule (fixed in PLAN.md): best mean macro-F1 among models under 100 ms CPU/message; ties go to the smaller model.

**Winner: tfidf-nonorm** (highest score among eligible (0.870)).


### Error analysis: tfidf-nonorm

47 of 186 messages have a wrong intent or mood (25.3%).

| Cause (first matching rule) | Errors |
|---|---|
| other | 34 |
| urdu_script | 11 |
| very_short | 1 |
| multi_intent | 1 |

Most common confusions:

- intent: other -> order_status: 10
- intent: complaint -> order: 8
- intent: order_status -> complaint: 8
- intent: complaint -> order_status: 5
- intent: order_status -> order: 3
- intent: other -> price_or_menu: 3
- intent: order -> order_status: 2
- intent: other -> order: 2
- intent: price_or_menu -> greeting_or_thanks: 2
- intent: complaint -> price_or_menu: 1

**other**

- `donuts khane ke baad tabiyat kharab ho gayi thanks`: gold complaint/neutral, predicted order/neutral
- `Sach batun to thora mayoos hun. patties khane ke baad tabiyat kharab ho gayi har dafa yehi hota hai`: gold complaint/unhappy, predicted order/unhappy
- `Sach batun to thora mayoos hun. bread khane ke baad tabiyat kharab ho gayi 😞`: gold complaint/unhappy, predicted price_or_menu/unhappy
- `Ye theek nahi hai. bread khane ke baad tabiyat kharab ho gayi har dafa yehi hota hai`: gold complaint/unhappy, predicted order/unhappy

**urdu_script**

- `جناب آرڈر میں 4 چیزیں کم ہیں`: gold complaint/neutral, predicted order/neutral
- `سچ کہوں تو تھوڑی مایوسی ہوئی۔ آرڈر میں 10 چیزیں کم ہیں 😞`: gold complaint/unhappy, predicted order/unhappy
- `حد ہے یار!! آرڈر میں 150 چیزیں کم ہیں ابھی حل کریں`: gold complaint/angry, predicted order_status/angry
- `یہ کیا بکواس سروس ہے! آرڈر میں 10 چیزیں کم ہیں نکمے لوگ 😡`: gold complaint/angry, predicted order_status/angry

**very_short**

- `rider nikal gaya?`: gold order_status/neutral, predicted complaint/neutral

**multi_intent**

- `Ye kia bakwas service hai! job hai? CV kahan bhejun !!!`: gold other/angry, predicted order_status/angry
