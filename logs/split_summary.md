# Dataset split summary

Held-out sites: 3 (names kept out of git)  |  forced to train: ePRKbd3lmeY  |  ratios [0.6, 0.2, 0.2]  |  seed 42

Counts after the 8 Dec 2026 data refresh (deleted/edited comments removed).

| Split | Rows | Spam | Legit | Videos | From Santika |
| --- | --- | --- | --- | --- | --- |
| train | 1767 | 747 | 1020 | 43 | 800 |
| val | 374 | 59 | 315 | 20 | 0 |
| test | 365 | 63 | 302 | 40 | 0 |
| test_heldout_site | 100 | 100 | 0 | 8 | 0 |
| test_ood | 157 | 3 | 154 | 20 | 0 |

Removed as copies of an evaluation text (leakage guard): train 13, val 3

Own in-domain videos per split: train 43, val 20, test 40
