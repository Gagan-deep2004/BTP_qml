**Effect of NISQ noise: delay (s) with the noisy circuit (1024 shots) / the exact noise-free circuit**

| Model | Training seed | Low | Medium | High |
|---|---|---|---|---|
| PQ-ITS v2 | 6000 | 96.1 / 93.8 (−2.4 %) | 105.9 / 104.2 (−1.6 %) | 124.3 / 122.4 (−1.5 %) |
| PQ-ITS v2 | 7000 | 104.9 / 104.0 (−0.8 %) | 124.5 / 123.8 (−0.5 %) | 149.1 / 147.8 (−0.9 %) |
| PQ-ITS v2 | 8000 | 87.5 / 87.6 (+0.1 %) | 99.7 / 99.9 (+0.3 %) | 121.5 / 121.4 (−0.1 %) |
| **Mean of 3** | – | **96.1 / 95.1 (−1.1 %)** | **110.0 / 109.3 (−0.6 %)** | **131.6 / 130.5 (−0.8 %)** |
| Paired t-test across copies | 3 pairs | p = 0.27 | p = 0.34 | p = 0.17 |

Same trained parameters, same 30 test seeds per density. Noisy: density-matrix simulation with the base paper's noise model (T1 85 µs, T2 90 µs, gate errors 2.5e-4 / 1.3e-3) and 1024 shots per decision. Noise-free: exact p_switch, no shot noise. Change in brackets.
