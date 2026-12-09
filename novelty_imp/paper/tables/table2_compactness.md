**Model size and quantum cost per decision**

| Model | Trainable parameters | Decision | Shots / decision | QPU time / decision (ms) | Delay, medium (s) |
|---|---|---|---|---|---|
| Base Q-ITS | 64 | split + routing, every 10 s | 8192 | 98.3 | 142.8 |
| **PQ-ITS v2** | 36 | keep/switch phase, every 5 s | 1024 | 12.3 | 110.0 |
| Classical twin | 37 | keep/switch phase, every 5 s | – | – | 108.4 |
| DQN | 17,986 | phase choice, every 5 s | – | – | 79.9 |
| Max-pressure + max green | 0 | phase choice, every 5 s | – | – | 117.7 |

QPU time = shots × 12 µs per shot (circuit, readout and reset), the latency model of the base paper (Eq. 6). Learned models: mean of 3 trained copies.
