**Settings of PQ-ITS v2, the classical twin and the DQN baseline**

| Part | Setting | Value |
|---|---|---|
| Circuit | qubits, layers, parameters | 4, 3, 36 |
| Circuit | encoding | angle encoding, inputs re-uploaded in every layer |
| Circuit | test-time backend | noisy density matrix, 1024 shots |
| Noise (base paper) | T1, T2 | 85 µs, 90 µs |
| Noise (base paper) | 1- / 2-qubit gate error | 0.00025, 0.0013 |
| Control | decision interval, min green, max green | 5 s, 5 s, 60 s |
| Control | switch rule | p_switch > 0.5 |
| Warm start | imitation data | max-pressure on 6 episodes (seeds 3500–3501), 4000 states |
| Warm start | loss, optimiser | cross-entropy + 10^-3 L2, L-BFGS-B |
| SPSA | iterations, episode length | 100, 600 s |
| SPSA | c, first step s1 | 0.3, 0.2 |
| SPSA | gain exponents, A | 0.602, 0.101, 10 |
| SPSA | episodes per iteration | 6 (θ ± c_k Δ_k on 3 densities, common random numbers) |
| SPSA | validation | every 10 iterations on seeds 3900–3902; best θ kept |
| Seeds | training / test | 6000, 7000, 8000 / 42–71 |
| Classical twin | network | 4-6-1, tanh hidden, sigmoid output, 37 parameters |
| DQN baseline | layers, learning rate, γ | 64-128-64, 0.001, 0.95 |
| DQN baseline | episodes, ε schedule, batch | 500 × 600 s, 1.0 → 0.05, 64 |
