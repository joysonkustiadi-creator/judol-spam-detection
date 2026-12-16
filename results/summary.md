# Results

| Exp | Model | Test P | Test R | Test F1 | Test PR-AUC | P@50 | Held-out-site recall | OOD FPR | Params | Train s | ms/comment |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Reference | TF-IDF char 2-5 + LR, raw text, own+Santika | 0.845 | 0.952 | 0.896 | 0.960 | 0.980 | 0.720 | 0.078 | 16,681 | 3 | 0.13 |
| Baseline | char-CNN, raw text, own+Santika | 0.908 ± 0.069 | 0.829 ± 0.049 | 0.863 ± 0.028 | 0.936 ± 0.014 | 0.968 ± 0.010 | 0.534 ± 0.202 | 0.078 ± 0.017 | 144,385 | 55 | 0.65 |
| E1 | IndoBERT fine-tuned, raw text, own+Santika | 0.904 ± 0.029 | 0.984 ± 0.022 | 0.942 ± 0.015 | 0.996 ± 0.000 | 1.000 ± 0.000 | 0.983 ± 0.005 | 0.050 ± 0.011 | 124,442,882 | 77 | 13.76 |
| E2 | char-CNN + obfuscation augmentation | 0.862 ± 0.051 | 0.809 ± 0.017 | 0.834 ± 0.021 | 0.910 ± 0.024 | 0.968 ± 0.010 | 0.778 ± 0.088 | 0.074 ± 0.014 | 152,897 | 78 | 0.55 |
| E2 | IndoBERT + obfuscation augmentation | 0.871 ± 0.015 | 0.958 ± 0.033 | 0.912 ± 0.011 | 0.986 ± 0.007 | 1.000 ± 0.000 | 0.973 ± 0.017 | 0.056 ± 0.022 | 124,442,882 | 116 | 13.45 |
| E3 | TF-IDF + LR, normalized text | 0.857 | 0.857 | 0.857 | 0.946 | 0.980 | 0.680 | 0.032 | 16,247 | 0 | 0.07 |
| E3 | char-CNN, normalized text | 0.720 ± 0.058 | 0.787 ± 0.008 | 0.750 ± 0.028 | 0.876 ± 0.011 | 0.940 ± 0.013 | 0.968 ± 0.045 | 0.140 ± 0.039 | 133,569 | 57 | 0.53 |
| E3 | IndoBERT, normalized text | 0.941 ± 0.007 | 0.921 ± 0.000 | 0.930 ± 0.004 | 0.965 ± 0.007 | 1.000 ± 0.000 | 0.987 ± 0.019 | 0.033 ± 0.011 | 124,442,882 | 75 | 13.55 |
| E4 | TF-IDF + LR, own data only | 0.826 | 0.905 | 0.864 | 0.956 | 0.960 | 0.510 | 0.019 | 11,784 | 0 | 0.07 |
| E4 | TF-IDF + LR, Santika only | 0.532 | 0.667 | 0.592 | 0.619 | 0.600 | 0.650 | 0.084 | 8,644 | 0 | 0.06 |
| E4 | char-CNN, own data only | 0.788 ± 0.078 | 0.867 ± 0.041 | 0.822 ± 0.032 | 0.923 ± 0.008 | 0.936 ± 0.015 | 0.386 ± 0.196 | 0.153 ± 0.041 | 137,217 | 28 | 0.67 |
| E4 | char-CNN, Santika only | 0.570 ± 0.102 | 0.333 ± 0.073 | 0.419 ± 0.082 | 0.593 ± 0.063 | 0.576 ± 0.078 | 0.478 ± 0.151 | 0.078 ± 0.023 | 139,265 | 40 | 0.62 |

char-CNN rows: mean ± std over 5 seeds; IndoBERT rows: 3 seeds (GPU budget). Threshold for every model is picked on the validation set (max F1), then frozen. Held-out-site set is all spam, so only recall is defined. OOD = non-MLBB videos (3 spam / 154 legit).
