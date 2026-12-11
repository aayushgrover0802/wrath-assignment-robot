# Latency budget (main, 20 trials, i7-11800H, ONNX Runtime 4 threads)

| Module | mean per cycle | worst | share of loop |
|---|---|---|---|
| detector | 15.18 ms | 23.67 ms | 93 % |
| identify | 0.50 ms | 6.52 ms | 3 % |
| range | 0.01 ms | 0.03 ms | 0 % |
| tracker | 0.12 ms | 0.34 ms | 1 % |
| planner | 0.28 ms | 9.71 ms | 2 % |
| mapping | 0.15 ms | 0.55 ms | 1 % |
| **full perception+control cycle** | **16.38 ms** | **31.50 ms** | 100 % |

Achieved control rate: 9.99 Hz (timer at 10 Hz; brief requires >= 5 Hz). Headroom: the worst cycle (32 ms) is under the 100 ms tick and the 200 ms 5 Hz budget.
Mapping runs in the /scan callback (10 Hz), outside the control tick.
