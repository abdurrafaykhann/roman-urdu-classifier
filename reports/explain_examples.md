# Explanation examples (shipped encoder, integrated gradients, 24 steps)

Scores are normalised to the largest absolute value in each message; positive = pushes toward the predicted class.

- `mera order kahan hai!!! 3 ghante ho gaye` -> intent **order_status** (0.95), mood **angry** (0.97); IG took 2.9s, completeness error 0.026
  - intent words: mera (+1.00), 3 (+0.50), ghante (+0.37)
  - mood words: hai!!! (+1.00), ghante (+0.33), 3 (-0.23)
- `cake bilkul kuchla hua aya, paise wapis karo` -> intent **complaint** (0.97), mood **unhappy** (0.39); IG took 3.6s, completeness error 0.279
  - intent words: bilkul (+1.00), aya, (+0.80), cake (+0.45)
  - mood words: bilkul (+1.00), cake (-0.97), kuchla (-0.75)
- `chocolate cake 2 pound kitne ka hai` -> intent **price_or_menu** (0.82), mood **neutral** (0.92); IG took 3.4s, completeness error 0.015
  - intent words: lb (+1.00), kitne (+0.68), chocolate (+0.58)
  - mood words: lb (+1.00), 2 (+0.97), ka (-0.56)
- `Do you deliver to Bahria Town?` -> intent **delivery_or_area** (0.99), mood **neutral** (0.79); IG took 3.6s, completeness error 0.016
  - intent words: town? (+1.00), deliver (+0.83), bahria (+0.32)
  - mood words: do (+1.00), deliver (-0.62), you (-0.60)
- `میرا آرڈر کہاں ہے؟` -> intent **price_or_menu** (0.82), mood **neutral** (0.52); IG took 2.7s, completeness error 0.050
  - intent words: آرڈر (+1.00), میرا (-0.75), ہے؟ (+0.56)
  - mood words: میرا (+1.00), آرڈر (-0.87), کہاں (-0.48)
- `wah wah kya service hai, 3 ghante late 👏` -> intent **greeting_or_thanks** (0.86), mood **angry** (0.96); IG took 3.3s, completeness error 0.022
  - intent words: 👏 (+1.00), ghante (+0.90), 3 (-0.69)
  - mood words: 👏 (+1.00), hai, (+0.95), service (+0.59)
- `shukriya, cake zabardast tha` -> intent **greeting_or_thanks** (1.00), mood **neutral** (0.55); IG took 2.9s, completeness error 0.839
  - intent words: shukriya, (+1.00), tha (+0.22), cake (+0.09)
  - mood words: shukriya, (+1.00), zabardast (-0.93), tha (-0.55)

Rank correlation between integrated gradients and occlusion on these 7 messages (intent): mean 0.42 (1 = identical ranking).