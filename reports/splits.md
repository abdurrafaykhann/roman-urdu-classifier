# Split report

sources: ['synthetic_gemini', 'synthetic_groq', 'synthetic_templates']
dedupe: {"input": 4272, "exact_removed": 359, "near_removed": 202, "kept": 3711, "threshold": 0.8}
removed because they resemble human dev/test: 27
leakage check: ok=True

## intent
```
intent                           train             val             dev            test
--------------------------------------------------------------------------------------
complaint                  193 ( 6.0%)      30 ( 6.7%)      10 (14.7%)      37 (13.5%)
custom_cake                137 ( 4.2%)      22 ( 4.9%)       7 (10.3%)      24 ( 8.7%)
delivery_or_area           366 (11.3%)      50 (11.2%)       7 (10.3%)      32 (11.6%)
greeting_or_thanks         102 ( 3.1%)      16 ( 3.6%)       6 ( 8.8%)      25 ( 9.1%)
order                     1170 (36.1%)     168 (37.8%)       9 (13.2%)      35 (12.7%)
order_status               146 ( 4.5%)      21 ( 4.7%)       7 (10.3%)      29 (10.5%)
other                       98 ( 3.0%)      12 ( 2.7%)      10 (14.7%)      35 (12.7%)
payment                    131 ( 4.0%)      13 ( 2.9%)       5 ( 7.4%)      27 ( 9.8%)
price_or_menu              896 (27.7%)     113 (25.4%)       7 (10.3%)      31 (11.3%)
TOTAL                             3239             445              68             275
```

## mood
```
mood                             train             val             dev            test
--------------------------------------------------------------------------------------
angry                      674 (20.8%)      77 (17.3%)       9 (13.2%)      31 (11.3%)
happy                      657 (20.3%)      84 (18.9%)       7 (10.3%)      34 (12.4%)
neutral                    992 (30.6%)     142 (31.9%)      39 (57.4%)     155 (56.4%)
unhappy                    916 (28.3%)     142 (31.9%)      13 (19.1%)      55 (20.0%)
TOTAL                             3239             445              68             275
```

## lang
```
lang                             train             val             dev            test
--------------------------------------------------------------------------------------
english                    949 (29.3%)     103 (23.1%)      17 (25.0%)      81 (29.5%)
mixed                      960 (29.6%)     166 (37.3%)      11 (16.2%)      50 (18.2%)
roman_urdu                 930 (28.7%)     117 (26.3%)      28 (41.2%)      91 (33.1%)
urdu_script                400 (12.3%)      59 (13.3%)      12 (17.6%)      53 (19.3%)
TOTAL                             3239             445              68             275
```

## source
```
source                           train             val             dev            test
--------------------------------------------------------------------------------------
ai_written                   0 ( 0.0%)       0 ( 0.0%)      58 (85.3%)     223 (81.1%)
human                        0 ( 0.0%)       0 ( 0.0%)      10 (14.7%)      52 (18.9%)
synthetic                 1884 (58.2%)     269 (60.4%)       0 ( 0.0%)       0 ( 0.0%)
template                  1355 (41.8%)     176 (39.6%)       0 ( 0.0%)       0 ( 0.0%)
TOTAL                             3239             445              68             275
```

## test messages closest to a training message
```
0.79  'who won the match yesterday?' ~ 'who won the match yesterday? thanks'
0.78  'cake pe photo lag jati hai?' ~ 'Salaam, cake pe photo lag jati hai?'
0.77  "what's the minimum order for delivery" ~ 'Hi, what is the minimum order for delivery'
0.76  'job hai? CV kahan bhejun' ~ 'Please job hai? CV kahan bhejun'
0.75  'account number bhej do' ~ 'Please account number bhej do'
0.74  'کل میچ کون جیتا؟' ~ 'جناب کل میچ کون جیتا؟'
0.71  'do you give baking classes?' ~ 'Hi, do you give baking classes? thanks'
0.71  'ok thanks bye' ~ 'Hi, ok thanks, bye thanks'
0.70  'جی ہاں آرڈر کنفرم کر دیں' ~ 'ماشاءاللہ! جی ہاں آرڈر کنفرم کر دیں 😍'
0.70  'salaam, kaise hain?' ~ 'salaam, kaise hain thanks'
```