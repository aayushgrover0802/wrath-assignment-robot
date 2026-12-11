# Offline perception: chair_yolo11n_416

300 frames, seeds 100-129, red chair visible (>= 300 px) in 222.
Operating point: detector conf >= 0.25, red_fraction >= 0.1, red_span >= 0.6.

## Target identification
* **Overall: P 0.977, R 0.964 (TP 215, FP 5, FN 8)**
* False positives by what they hit: {"FP:decoy": 2, "FP:red_distractor": 2, "FP:background": 1}
* lighting: P 0.938, R 0.938 (TP 45, FP 3, FN 3)
* noise: P 0.988, R 0.965 (TP 83, FP 1, FN 3)
* nominal: P 0.989, R 0.978 (TP 87, FP 1, FN 2)
* 1-2 m: P 0.986, R 0.972 (TP 69, FP 1, FN 2)
* 2-4 m: P 0.986, R 0.986 (TP 73, FP 1, FN 1)
* 4-6 m: P 0.976, R 0.932 (TP 41, FP 1, FN 3)
* <1 m: P 0.941, R 0.941 (TP 32, FP 2, FN 2)

## Detector alone (COCO 'chair', IoU >= 0.3, at the operating conf)
* red chair detected in 219/222 visible frames
* decoy chairs detected 146/159
* red barrel/box called 'chair' 3/100

## Confidence sweep
| conf | precision | recall | TP | FP | FN |
|---|---|---|---|---|---|
| 0.05 | 0.9283 | 0.9283 | 207 | 16 | 16 |
| 0.1 | 0.9505 | 0.9462 | 211 | 11 | 12 |
| 0.15 | 0.9685 | 0.9641 | 215 | 7 | 8 |
| 0.25 | 0.9773 | 0.9641 | 215 | 5 | 8 |
| 0.35 | 0.977 | 0.9507 | 212 | 5 | 11 |
| 0.5 | 0.9906 | 0.9417 | 210 | 2 | 13 |
| 0.65 | 1.0 | 0.9324 | 207 | 0 | 15 |

## Range and bearing on true positives
| true range | n | ground: valid | ground: median abs err | ground: p90 | height: valid | height: median abs err | height: p90 | bearing median abs err |
|---|---|---|---|---|---|---|---|---|
| <1 m | 32 | 31/32 | 0.023 m | 0.061 m | 2/32 | 0.164 m | 0.171 m | 1.26° |
| 1-2 m | 69 | 69/69 | 0.020 m | 0.063 m | 56/69 | 0.047 m | 0.251 m | 0.64° |
| 2-4 m | 73 | 73/73 | 0.053 m | 0.229 m | 73/73 | 0.086 m | 2.511 m | 0.26° |
| 4-6 m | 41 | 41/41 | 0.126 m | 0.381 m | 41/41 | 0.166 m | 1.087 m | 0.21° |

![range](range_bearing.png)

## Timing (this CPU)
* detector: mean 14.3 ms, p95 15.4 ms, max 18.9 ms
* identification (all boxes in frame): mean 0.6 ms, p95 1.4 ms, max 2.9 ms
* range + bearing: mean 0.0 ms, p95 0.0 ms, max 0.0 ms
