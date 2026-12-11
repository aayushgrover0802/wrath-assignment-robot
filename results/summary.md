# Closed-loop results

### main (20 trials, seeds 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19)

| Metric | Result |
|---|---|
| Success rate | 16/20 = 80 % |
| Wrong-target rate (stopped at a decoy) | 0/20 |
| Final range error, median / worst (successes) | 0.039 m / 0.079 m |
| Final heading error, median / worst (successes) | 1.030 deg / 1.410 deg |
| Time to reach target, median (successes) | 14.6 s |
| Collisions, total | 0 |
| Loop rate on CPU | 10.0 Hz achieved; perception+control cycle mean 16.4 ms, worst 31.5 ms |
| Failure reasons | {'timeout': 4} |

### ablation_height (10 trials, seeds 0, 1, 2, 3, 4, 5, 6, 7, 8, 9)

| Metric | Result |
|---|---|
| Success rate | 1/10 = 10 % |
| Wrong-target rate (stopped at a decoy) | 0/10 |
| Final range error, median / worst (successes) | 0.174 m / 0.174 m |
| Final heading error, median / worst (successes) | 1.330 deg / 1.330 deg |
| Time to reach target, median (successes) | 17.9 s |
| Collisions, total | 0 |
| Loop rate on CPU | 10.0 Hz achieved; perception+control cycle mean 17.1 ms, worst 168.2 ms |
| Failure reasons | {'timeout': 9} |

### stress_pitch5 (10 trials, seeds 0, 1, 2, 3, 4, 5, 6, 7, 8, 9)

| Metric | Result |
|---|---|
| Success rate | 0/10 = 0 % |
| Wrong-target rate (stopped at a decoy) | 0/10 |
| Final range error, median / worst (successes) | n/a |
| Final heading error, median / worst (successes) | n/a |
| Time to reach target, median | n/a |
| Collisions, total | 0 |
| Loop rate on CPU | 10.0 Hz achieved; perception+control cycle mean 17.3 ms, worst 46.9 ms |
| Failure reasons | {'range': 6, 'timeout': 4} |

### stress_det2hz (10 trials, seeds 0, 1, 2, 3, 4, 5, 6, 7, 8, 9)

| Metric | Result |
|---|---|
| Success rate | 1/10 = 10 % |
| Wrong-target rate (stopped at a decoy) | 0/10 |
| Final range error, median / worst (successes) | 0.055 m / 0.055 m |
| Final heading error, median / worst (successes) | 0.310 deg / 0.310 deg |
| Time to reach target, median (successes) | 32.5 s |
| Collisions, total | 0 |
| Loop rate on CPU | 10.0 Hz achieved; perception+control cycle mean 3.5 ms, worst 27.4 ms |
| Failure reasons | {'timeout': 9} |
