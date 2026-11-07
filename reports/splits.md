# Split report

sources: ['synthetic_templates']
dedupe: {"input": 2052, "exact_removed": 295, "near_removed": 199, "kept": 1558, "threshold": 0.8}
removed because they resemble human dev/test: 0
leakage check: ok=True

## intent
```
intent                           train             val
------------------------------------------------------
complaint                  193 (14.1%)      30 (16.1%)
custom_cake                138 (10.1%)      22 (11.8%)
delivery_or_area           160 (11.7%)      20 (10.8%)
greeting_or_thanks         113 ( 8.2%)      14 ( 7.5%)
order                      191 (13.9%)      27 (14.5%)
order_status               148 (10.8%)      21 (11.3%)
other                       98 ( 7.1%)      19 (10.2%)
payment                    133 ( 9.7%)      15 ( 8.1%)
price_or_menu              198 (14.4%)      18 ( 9.7%)
TOTAL                             1372             186
```

## mood
```
mood                             train             val
------------------------------------------------------
angry                      312 (22.7%)      50 (26.9%)
happy                      201 (14.7%)      20 (10.8%)
neutral                    532 (38.8%)      72 (38.7%)
unhappy                    327 (23.8%)      44 (23.7%)
TOTAL                             1372             186
```

## lang
```
lang                             train             val
------------------------------------------------------
english                    448 (32.7%)      70 (37.6%)
mixed                      317 (23.1%)      44 (23.7%)
roman_urdu                 242 (17.6%)      39 (21.0%)
urdu_script                365 (26.6%)      33 (17.7%)
TOTAL                             1372             186
```

## source
```
source                           train             val
------------------------------------------------------
template                 1372 (100.0%)    186 (100.0%)
TOTAL                             1372             186
```
