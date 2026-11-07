# Split report

sources: ['synthetic_groq', 'synthetic_gemini']
dedupe: {"input": 2220, "exact_removed": 64, "near_removed": 3, "kept": 2153, "threshold": 0.8}
removed because they resemble human dev/test: 0
leakage check: ok=True

## intent
```
intent                           train             val             dev            test
--------------------------------------------------------------------------------------
complaint                    0 ( 0.0%)       0 ( 0.0%)      10 (14.7%)      37 (13.5%)
custom_cake                  0 ( 0.0%)       0 ( 0.0%)       7 (10.3%)      24 ( 8.7%)
delivery_or_area           223 (11.6%)      14 ( 6.2%)       7 (10.3%)      32 (11.6%)
greeting_or_thanks           0 ( 0.0%)       0 ( 0.0%)       6 ( 8.8%)      25 ( 9.1%)
order                     1002 (51.9%)     120 (53.6%)       9 (13.2%)      35 (12.7%)
order_status                 0 ( 0.0%)       0 ( 0.0%)       7 (10.3%)      29 (10.5%)
other                        0 ( 0.0%)       0 ( 0.0%)      10 (14.7%)      35 (12.7%)
payment                      0 ( 0.0%)       0 ( 0.0%)       5 ( 7.4%)      27 ( 9.8%)
price_or_menu              704 (36.5%)      90 (40.2%)       7 (10.3%)      31 (11.3%)
TOTAL                             1929             224              68             275
```

## mood
```
mood                             train             val             dev            test
--------------------------------------------------------------------------------------
angry                      359 (18.6%)      30 (13.4%)       9 (13.2%)      31 (11.3%)
happy                      464 (24.1%)      60 (26.8%)       7 (10.3%)      34 (12.4%)
neutral                    494 (25.6%)      59 (26.3%)      39 (57.4%)     155 (56.4%)
unhappy                    612 (31.7%)      75 (33.5%)      13 (19.1%)      55 (20.0%)
TOTAL                             1929             224              68             275
```

## lang
```
lang                             train             val             dev            test
--------------------------------------------------------------------------------------
english                    527 (27.3%)      17 ( 7.6%)      17 (25.0%)      81 (29.5%)
mixed                      685 (35.5%)      84 (37.5%)      11 (16.2%)      50 (18.2%)
roman_urdu                 663 (34.4%)     109 (48.7%)      28 (41.2%)      91 (33.1%)
urdu_script                 54 ( 2.8%)      14 ( 6.2%)      12 (17.6%)      53 (19.3%)
TOTAL                             1929             224              68             275
```

## source
```
source                           train             val             dev            test
--------------------------------------------------------------------------------------
ai_written                   0 ( 0.0%)       0 ( 0.0%)      58 (85.3%)     223 (81.1%)
human                        0 ( 0.0%)       0 ( 0.0%)      10 (14.7%)      52 (18.9%)
synthetic                1929 (100.0%)    224 (100.0%)       0 ( 0.0%)       0 ( 0.0%)
TOTAL                             1929             224              68             275
```

## test messages closest to a training message
```
0.56  'yes confirm kar do' ~ 'order confirm kar do'
0.45  'Federal B Area delivery charges kitne hain' ~ 'federal b area delivery ka wait kitna'
0.43  'chocolate cake kitne ka hai 2 pound' ~ 'menu mein chocolate cake kis size ka hai'
0.42  '4000 se upar delivery free hai?' ~ 'pechs ko delivery free hai?'
0.41  'sugar free cake hai kya?' ~ 'sugar free cake kahan milay'
0.41  'chai delivery hoti hai? wo kitne ki hai' ~ 'delivery fee kitni hoti hai'
0.36  'status of my custom cake order please' ~ 'eggless cake order please'
0.36  'how long does delivery to Clifton take' ~ 'how long is delivery time'
0.35  'do you deliver to Bahria Town?' ~ 'why cant you deliver to bahadurabad'
0.35  'Gulistan e Jauhar ka delivery charge kya hai' ~ 'pechs pe delivery charge kya'
```