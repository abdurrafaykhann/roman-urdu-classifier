### TF-IDF + LR augmentation ablation, evaluated on VAL (not the human test set), seeds [13, 42, 2026, 7, 99]

**intent macro-F1**

| Setting | mean ± std | gain vs base | verdict |
|---|---|---|---|
| base | 0.740 ± 0.000 | +0.000 ± 0.000 | reference |
| spelling | 0.730 ± 0.002 | -0.010 ± 0.002 | hurt |
| vowels | 0.746 ± 0.007 | +0.006 ± 0.007 | no clear effect |
| typos | 0.754 ± 0.010 | +0.014 ± 0.010 | no clear effect |
| codeswitch | 0.747 ± 0.006 | +0.007 ± 0.006 | no clear effect |
| emoji | 0.735 ± 0.005 | -0.005 ± 0.005 | no clear effect |
| all | 0.745 ± 0.009 | +0.005 ± 0.009 | no clear effect |
| no normalizer | 0.740 ± 0.000 | +0.000 ± 0.000 | no clear effect |

**mood macro-F1**

| Setting | mean ± std | gain vs base | verdict |
|---|---|---|---|
| base | 1.000 ± 0.000 | +0.000 ± 0.000 | reference |
| spelling | 1.000 ± 0.000 | +0.000 ± 0.000 | no clear effect |
| vowels | 1.000 ± 0.000 | +0.000 ± 0.000 | no clear effect |
| typos | 1.000 ± 0.000 | +0.000 ± 0.000 | no clear effect |
| codeswitch | 1.000 ± 0.000 | +0.000 ± 0.000 | no clear effect |
| emoji | 1.000 ± 0.000 | +0.000 ± 0.000 | no clear effect |
| all | 1.000 ± 0.000 | +0.000 ± 0.000 | no clear effect |
| no normalizer | 1.000 ± 0.000 | +0.000 ± 0.000 | no clear effect |
