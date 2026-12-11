# Offline perception: oracle

300 frames, seeds 100-129, red chair visible (>= 300 px) in 222.
Operating point: detector conf >= 1.0, red_fraction >= 0.1, red_span >= 0.6.

## Target identification
* **Overall: P 0.986, R 0.986 (TP 219, FP 3, FN 3)**
* False positives by what they hit: {"FP:decoy": 3}
* lighting: P 0.958, R 0.958 (TP 46, FP 2, FN 2)
* noise: P 0.988, R 0.988 (TP 84, FP 1, FN 1)
* nominal: P 1.000, R 1.000 (TP 89, FP 0, FN 0)
* 1-2 m: P 0.986, R 0.986 (TP 70, FP 1, FN 1)
* 2-4 m: P 1.000, R 1.000 (TP 74, FP 0, FN 0)
* 4-6 m: P 1.000, R 1.000 (TP 43, FP 0, FN 0)
* <1 m: P 0.941, R 0.941 (TP 32, FP 2, FN 2)

## Range and bearing on true positives
| true range | n | ground: valid | ground: median abs err | ground: p90 | height: valid | height: median abs err | height: p90 | bearing median abs err |
|---|---|---|---|---|---|---|---|---|
| <1 m | 32 | 32/32 | 0.018 m | 0.076 m | 3/32 | 0.183 m | 0.218 m | 1.38° |
| 1-2 m | 70 | 70/70 | 0.026 m | 0.067 m | 56/70 | 0.049 m | 0.257 m | 0.63° |
| 2-4 m | 74 | 74/74 | 0.045 m | 0.205 m | 74/74 | 0.085 m | 1.491 m | 0.27° |
| 4-6 m | 43 | 43/43 | 0.079 m | 0.215 m | 43/43 | 0.160 m | 0.337 m | 0.15° |

![range](range_bearing.png)

## Timing (this CPU)
* detector: n/a
* identification (all boxes in frame): mean 0.4 ms, p95 1.1 ms, max 2.2 ms
* range + bearing: mean 0.0 ms, p95 0.0 ms, max 0.0 ms
