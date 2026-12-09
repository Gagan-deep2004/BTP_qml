**SUMO evaluation setup**

| Item | Setting |
|---|---|
| Simulator | SUMO 1.27.1, closed loop through TraCI, 1 s steps |
| Network | 25 × 25 grid, 625 signalised intersections, 100 m links, 2 lanes |
| Demand | randomTrips, Poisson-like arrivals, every trip crosses ≥ 2 intersections |
| Density levels | 30 / 60 / 90 % of λ_max = 13.12 veh/s: 3.94 / 7.87 / 11.81 veh/s |
| Run length | 1800 s |
| Device data | 60 % of vehicles report position and speed |
| Signals | two phases (N–S, E–W), 3 s amber after each green |
| Metric | average delay per vehicle = time loss + insertion delay, unfinished vehicles included |
| Test | 30 seeds (42–71) per density, identical for every controller |
