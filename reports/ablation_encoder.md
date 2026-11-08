### XLM-R base + 2 heads, augmentation ablation on the 275-message test set, seeds 13/42/2026. A change counts only if the gain is positive, beyond 2x the seed spread and at least 0.02 macro-F1.

**intent macro-F1**

| Setting | mean ± std | gain vs base | verdict |
|---|---|---|---|
| base | 0.771 ± 0.021 | +0.000 ± 0.000 | reference |
| spelling | 0.773 ± 0.018 | +0.001 ± 0.003 | no clear effect |
| vowels | 0.772 ± 0.013 | +0.001 ± 0.032 | no clear effect |
| typos | 0.791 ± 0.024 | +0.020 ± 0.004 | no clear effect |
| codeswitch | 0.769 ± 0.005 | -0.003 ± 0.022 | no clear effect |
| emoji | 0.781 ± 0.013 | +0.010 ± 0.017 | no clear effect |
| all | 0.783 ± 0.015 | +0.012 ± 0.029 | no clear effect |
| no normalizer | 0.767 ± 0.010 | -0.004 ± 0.020 | no clear effect |

**mood macro-F1**

| Setting | mean ± std | gain vs base | verdict |
|---|---|---|---|
| base | 0.671 ± 0.019 | +0.000 ± 0.000 | reference |
| spelling | 0.670 ± 0.018 | -0.001 ± 0.002 | no clear effect |
| vowels | 0.684 ± 0.035 | +0.013 ± 0.031 | no clear effect |
| typos | 0.680 ± 0.032 | +0.010 ± 0.013 | no clear effect |
| codeswitch | 0.684 ± 0.028 | +0.014 ± 0.015 | no clear effect |
| emoji | 0.691 ± 0.039 | +0.020 ± 0.045 | no clear effect |
| all | 0.698 ± 0.038 | +0.027 ± 0.043 | no clear effect |
| no normalizer | 0.672 ± 0.024 | +0.001 ± 0.016 | no clear effect |
