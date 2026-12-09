**Every trained copy: best validation objective and test delay (s)**

| Model | Training seed | Validation J | Low | Medium | High |
|---|---|---|---|---|---|
| PQ-ITS v2 | 6000 | 0.5593 | 96.1 | 105.9 | 124.3 |
| PQ-ITS v2 | 7000 | 0.6254 | 104.9 | 124.5 | 149.1 |
| PQ-ITS v2 | 8000 | 0.5434 | 87.5 | 99.7 | 121.5 |
| Twin | 6000 | 0.6448 | 121.1 | 117.8 | 127.1 |
| Twin | 7000 | 0.5601 | 95.6 | 104.6 | 119.8 |
| Twin | 8000 | 0.5543 | 93.5 | 102.9 | 118.1 |
| Quantum vs twin | 3 vs 3 | – | p = 0.53 | p = 0.86 | p = 0.38 |

Validation J = delay / rule-based delay on validation seeds 3900–3902 (lower is better); it ranks the copies in the same order as the test delay. Last row: Welch t-test across the 3 copies of each model. Twin seed 6000 never improved on its warm start.
