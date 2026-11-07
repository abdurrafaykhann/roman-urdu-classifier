# Split report

sources: ['synthetic_gemini', 'synthetic_gemini_31lite', 'synthetic_gemma31b', 'synthetic_groq', 'synthetic_groq_oss20b', 'synthetic_groq_qwen27b']
dedupe: {"input": 6531, "exact_removed": 76, "near_removed": 9, "kept": 6446, "threshold": 0.8}
removed because they resemble human dev/test: 1
leakage check: ok=True

## intent
```
intent                           train             val             dev            test
--------------------------------------------------------------------------------------
complaint                  373 ( 6.6%)      59 ( 7.4%)      10 (14.7%)      37 (13.5%)
custom_cake                458 ( 8.1%)      60 ( 7.6%)       7 (10.3%)      24 ( 8.7%)
delivery_or_area           655 (11.6%)      90 (11.4%)       7 (10.3%)      32 (11.6%)
greeting_or_thanks         400 ( 7.1%)      60 ( 7.6%)       6 ( 8.8%)      25 ( 9.1%)
order                     1431 (25.3%)     179 (22.6%)       9 (13.2%)      35 (12.7%)
order_status               434 ( 7.7%)      60 ( 7.6%)       7 (10.3%)      29 (10.5%)
other                      375 ( 6.6%)      60 ( 7.6%)      10 (14.7%)      35 (12.7%)
payment                    419 ( 7.4%)      60 ( 7.6%)       5 ( 7.4%)      27 ( 9.8%)
price_or_menu             1108 (19.6%)     164 (20.7%)       7 (10.3%)      31 (11.3%)
TOTAL                             5653             792              68             275
```

## mood
```
mood                             train             val             dev            test
--------------------------------------------------------------------------------------
angry                     1184 (20.9%)     180 (22.7%)       9 (13.2%)      31 (11.3%)
happy                     1221 (21.6%)     194 (24.5%)       7 (10.3%)      34 (12.4%)
neutral                   1477 (26.1%)     195 (24.6%)      39 (57.4%)     155 (56.4%)
unhappy                   1771 (31.3%)     223 (28.2%)      13 (19.1%)      55 (20.0%)
TOTAL                             5653             792              68             275
```

## lang
```
lang                             train             val             dev            test
--------------------------------------------------------------------------------------
english                   1799 (31.8%)     220 (27.8%)      17 (25.0%)      81 (29.5%)
mixed                     1789 (31.6%)     261 (33.0%)      11 (16.2%)      50 (18.2%)
roman_urdu                1902 (33.6%)     279 (35.2%)      28 (41.2%)      91 (33.1%)
urdu_script                163 ( 2.9%)      32 ( 4.0%)      12 (17.6%)      53 (19.3%)
TOTAL                             5653             792              68             275
```

## source
```
source                           train             val             dev            test
--------------------------------------------------------------------------------------
ai_written                   0 ( 0.0%)       0 ( 0.0%)      58 (85.3%)     223 (81.1%)
human                        0 ( 0.0%)       0 ( 0.0%)      10 (14.7%)      52 (18.9%)
synthetic                5653 (100.0%)    792 (100.0%)       0 ( 0.0%)       0 ( 0.0%)
TOTAL                             5653             792              68             275
```

## test messages closest to a training message
```
0.74  'payment kar di hai 3450 ki, check kar lein' ~ 'Payment kar di hai, check kar lein.'
0.64  'where is my order SC-10421' ~ 'where is my order'
0.64  'chocolate cake kitne ka hai 2 pound' ~ 'Bhai, 2 pound ka chocolate cake kitne ka parega?'
0.62  'are you a bot or real person?' ~ 'are you a real person'
0.61  'theek hai' ~ 'Thnx, theek hai'
0.57  'Hey, I just need to change the delivery address for my order. Can you please update it for me? Thanks a lot! 😊' ~ 'I want to change the delivery address for my cake order. Can you please update it?'
0.57  'Card payment accept karte hain ya sirf cash?&#x20;' ~ 'aap log card payment accept karte hain kya ya sirf cash chalta hai?'
0.56  'yes confirm kar do' ~ 'order confirm kar do'
0.55  'do you give baking classes?' ~ 'do you offer baking classes'
0.54  "what's the minimum order for delivery" ~ 'minimum order for free delivery'
```