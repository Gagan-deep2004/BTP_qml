**Average delay per vehicle (s) on the SUMO 25×25 city, 30 test seeds per density**

| Controller | Low | Medium | High | Teleports / run |
|---|---|---|---|---|
| Fixed-time | 134.7 ± 0.4 | 140.6 ± 0.2 | 157.8 ± 0.5 | 0.0 |
| Rule-based | 139.0 ± 0.4 | 145.5 ± 0.3 | 161.7 ± 0.4 | 0.0 |
| Base Q-ITS | 136.1 ± 0.4 | 142.8 ± 0.3 | 159.9 ± 0.4 | 0.0 |
| Max-pressure | 133.8 ± 0.6 | 120.9 ± 0.3 | 128.1 ± 0.3 | 24.8 |
| Max-pressure + max green | 121.1 ± 0.4 | 117.7 ± 0.2 | 126.9 ± 0.3 | 0.0 |
| DQN | 70.4 ± 0.4 | 79.9 ± 0.2 | 98.4 ± 0.4 | 22.8 |
| Classical twin (mean of 3) | 103.4 [93.5–121.1] | 108.4 [102.9–117.8] | 121.7 [118.1–127.1] | 0.0 |
| **PQ-ITS v2 (mean of 3)** | **96.1 [87.5–104.9]** | **110.0 [99.7–124.5]** | **131.6 [121.5–149.1]** | **0.0** |

Baselines: mean ± 95 % CI over the test seeds. Learned models: mean of the 3 trained copies [range across copies]. Teleports: vehicles SUMO removed from gridlock, mean per run over all densities.
