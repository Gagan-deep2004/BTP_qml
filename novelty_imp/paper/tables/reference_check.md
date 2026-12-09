# B1: rule-based reference delay, test seeds vs validation seeds

Rule-based all-vehicle delay (1800 s runs). The SPSA objective divides each density's delay by this constant; the weights are the resulting share of each density in J.

| density | test seeds 42-71 (s) | validation seeds 3900-3902 (s) | difference (%) | weight in J, test | weight in J, validation |
|---|---|---|---|---|---|
| low | 139.0 | 139.7 | 0.52 | 0.3553 | 0.3544 |
| medium | 145.5 | 145.7 | 0.14 | 0.3393 | 0.3396 |
| high | 161.7 | 161.8 | 0.06 | 0.3054 | 0.306 |
