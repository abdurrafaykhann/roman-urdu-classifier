### TF-IDF + LR augmentation ablation on the TEST (human) (275 messages), seeds [13, 42, 2026, 7, 99]. A change counts only if the gain is positive, beyond 2x the seed spread and at least 0.02.

**intent macro-F1**

| Setting | mean ± std | gain vs base | verdict |
|---|---|---|---|
| base | 0.693 ± 0.000 | +0.000 ± 0.000 | reference |
| spelling | 0.692 ± 0.002 | -0.001 ± 0.002 | no clear effect |
| vowels | 0.691 ± 0.006 | -0.002 ± 0.006 | no clear effect |
| typos | 0.696 ± 0.005 | +0.003 ± 0.005 | no clear effect |
| codeswitch | 0.702 ± 0.000 | +0.009 ± 0.000 | no clear effect |
| emoji | 0.694 ± 0.004 | +0.001 ± 0.004 | no clear effect |
| all | 0.691 ± 0.008 | -0.002 ± 0.008 | no clear effect |
| no normalizer | 0.699 ± 0.000 | +0.006 ± 0.000 | no clear effect |

**mood macro-F1**

| Setting | mean ± std | gain vs base | verdict |
|---|---|---|---|
| base | 0.645 ± 0.000 | +0.000 ± 0.000 | reference |
| spelling | 0.651 ± 0.004 | +0.006 ± 0.004 | no clear effect |
| vowels | 0.617 ± 0.010 | -0.028 ± 0.010 | hurt |
| typos | 0.626 ± 0.007 | -0.020 ± 0.007 | no clear effect |
| codeswitch | 0.641 ± 0.006 | -0.005 ± 0.006 | no clear effect |
| emoji | 0.646 ± 0.005 | +0.000 ± 0.005 | no clear effect |
| all | 0.641 ± 0.012 | -0.004 ± 0.012 | no clear effect |
| no normalizer | 0.648 ± 0.000 | +0.003 ± 0.000 | no clear effect |
