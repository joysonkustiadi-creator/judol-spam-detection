# Error analysis (test + held-out-site + OOD)


## tfidf_lr (threshold 0.380)

**test**: 3 missed spam of 63, 11 false alarms of 302

Recall by obfuscation technique:

| technique       |   spam |   missed |   recall |
|:----------------|-------:|---------:|---------:|
| none            |     40 |        0 |    1     |
| styled_unicode  |     14 |        2 |    0.857 |
| digit_swap      |      8 |        1 |    0.875 |
| symbols_spacing |      1 |        0 |    1     |

False alarms by pool: random 6, hard_neg 4, candidate 1

**test_heldout_site**: 28 missed spam of 100, 0 false alarms of 0

Recall by obfuscation technique:

| technique      |   spam |   missed |   recall |
|:---------------|-------:|---------:|---------:|
| none           |     84 |       23 |    0.726 |
| styled_unicode |     14 |        5 |    0.643 |
| digit_swap     |      2 |        0 |    1     |

**test_ood**: 1 missed spam of 3, 12 false alarms of 154

Recall by obfuscation technique:

| technique       |   spam |   missed |   recall |
|:----------------|-------:|---------:|---------:|
| symbols_spacing |      2 |        0 |        1 |
| styled_unicode  |      1 |        1 |        0 |

False alarms by pool: random 6, hard_neg 4, candidate 2


## char_cnn (threshold 0.442)

**test**: 9 missed spam of 63, 3 false alarms of 302

Recall by obfuscation technique:

| technique       |   spam |   missed |   recall |
|:----------------|-------:|---------:|---------:|
| none            |     40 |        0 |    1     |
| styled_unicode  |     14 |        3 |    0.786 |
| digit_swap      |      8 |        6 |    0.25  |
| symbols_spacing |      1 |        0 |    1     |

False alarms by pool: random 1, hard_neg 1, candidate 1

**test_heldout_site**: 43 missed spam of 100, 0 false alarms of 0

Recall by obfuscation technique:

| technique      |   spam |   missed |   recall |
|:---------------|-------:|---------:|---------:|
| none           |     84 |       37 |    0.56  |
| styled_unicode |     14 |        6 |    0.571 |
| digit_swap     |      2 |        0 |    1     |

**test_ood**: 2 missed spam of 3, 12 false alarms of 154

Recall by obfuscation technique:

| technique       |   spam |   missed |   recall |
|:----------------|-------:|---------:|---------:|
| symbols_spacing |      2 |        2 |        0 |
| styled_unicode  |      1 |        0 |        1 |

False alarms by pool: random 10, hard_neg 1, candidate 1


## char_cnn_norm (threshold 0.104)

**test**: 13 missed spam of 63, 25 false alarms of 302

Recall by obfuscation technique:

| technique       |   spam |   missed |   recall |
|:----------------|-------:|---------:|---------:|
| none            |     40 |        0 |    1     |
| styled_unicode  |     14 |        8 |    0.429 |
| digit_swap      |      8 |        5 |    0.375 |
| symbols_spacing |      1 |        0 |    1     |

False alarms by pool: random 20, candidate 5

**test_heldout_site**: 0 missed spam of 100, 0 false alarms of 0

Recall by obfuscation technique:

| technique      |   spam |   missed |   recall |
|:---------------|-------:|---------:|---------:|
| none           |     84 |        0 |        1 |
| styled_unicode |     14 |        0 |        1 |
| digit_swap     |      2 |        0 |        1 |

**test_ood**: 3 missed spam of 3, 29 false alarms of 154

Recall by obfuscation technique:

| technique       |   spam |   missed |   recall |
|:----------------|-------:|---------:|---------:|
| symbols_spacing |      2 |        2 |        0 |
| styled_unicode  |      1 |        1 |        0 |

False alarms by pool: random 20, candidate 6, hard_neg 3


## indobert_norm (threshold 0.194)

**test**: 5 missed spam of 63, 4 false alarms of 302

Recall by obfuscation technique:

| technique       |   spam |   missed |   recall |
|:----------------|-------:|---------:|---------:|
| none            |     40 |        0 |    1     |
| styled_unicode  |     14 |        5 |    0.643 |
| digit_swap      |      8 |        0 |    1     |
| symbols_spacing |      1 |        0 |    1     |

False alarms by pool: random 3, candidate 1

**test_heldout_site**: 0 missed spam of 100, 0 false alarms of 0

Recall by obfuscation technique:

| technique      |   spam |   missed |   recall |
|:---------------|-------:|---------:|---------:|
| none           |     84 |        0 |        1 |
| styled_unicode |     14 |        0 |        1 |
| digit_swap     |      2 |        0 |        1 |

**test_ood**: 1 missed spam of 3, 5 false alarms of 154

Recall by obfuscation technique:

| technique       |   spam |   missed |   recall |
|:----------------|-------:|---------:|---------:|
| symbols_spacing |      2 |        0 |        1 |
| styled_unicode  |      1 |        1 |        0 |

False alarms by pool: random 2, hard_neg 2, candidate 1
