# Offline perception: yolo11n_416

300 frames, seeds 100-129, red chair visible (>= 300 px) in 222.
Operating point: detector conf >= 0.25, red_fraction >= 0.1, red_span >= 0.6.

## Target identification
* **Overall: P 0.983, R 0.257 (TP 57, FP 1, FN 165)**
* False positives by what they hit: {"FP:red_distractor": 1}
* lighting: P 0.933, R 0.292 (TP 14, FP 1, FN 34)
* noise: P 1.000, R 0.224 (TP 19, FP 0, FN 66)
* nominal: P 1.000, R 0.270 (TP 24, FP 0, FN 65)
* 1-2 m: P 1.000, R 0.394 (TP 28, FP 0, FN 43)
* 2-4 m: P 0.900, R 0.122 (TP 9, FP 1, FN 65)
* 4-6 m: P nan, R 0.000 (TP 0, FP 0, FN 43)
* <1 m: P 1.000, R 0.588 (TP 20, FP 0, FN 14)

## Detector alone (COCO 'chair', IoU >= 0.3, at the operating conf)
* red chair detected in 57/222 visible frames
* decoy chairs detected 14/159
* red barrel/box called 'chair' 2/100

## Confidence sweep
| conf | precision | recall | TP | FP | FN |
|---|---|---|---|---|---|
| 0.05 | 0.8667 | 0.4685 | 104 | 16 | 118 |
| 0.1 | 0.9271 | 0.4009 | 89 | 7 | 133 |
| 0.15 | 0.9639 | 0.3604 | 80 | 3 | 142 |
| 0.25 | 0.9828 | 0.2568 | 57 | 1 | 165 |
| 0.35 | 0.9773 | 0.1937 | 43 | 1 | 179 |
| 0.5 | 1.0 | 0.1351 | 30 | 0 | 192 |
| 0.65 | 1.0 | 0.0856 | 19 | 0 | 203 |

## Range and bearing on true positives
| true range | n | ground: valid | ground: median abs err | ground: p90 | height: valid | height: median abs err | height: p90 | bearing median abs err |
|---|---|---|---|---|---|---|---|---|
| <1 m | 20 | 20/20 | 0.018 m | 0.064 m | 11/20 | 0.212 m | 0.256 m | 1.49° |
| 1-2 m | 28 | 28/28 | 0.039 m | 0.078 m | 23/28 | 0.051 m | 0.218 m | 0.72° |
| 2-4 m | 9 | 9/9 | 0.058 m | 0.104 m | 9/9 | 0.129 m | 0.316 m | 0.33° |

![range](range_bearing.png)

## Timing (this CPU)
* detector: mean 13.8 ms, p95 14.2 ms, max 14.5 ms
* identification (all boxes in frame): mean 0.3 ms, p95 1.1 ms, max 3.3 ms
* range + bearing: mean 0.0 ms, p95 0.0 ms, max 0.0 ms
