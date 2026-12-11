# Stress-test predictions (written and committed BEFORE running them)

Baseline to compare against (tag `main`): 17/21 success, 0 wrong targets, 0 collisions,
final range error median 4.1 cm, median time 14.1 s, loop 10 Hz (16.5 ms mean).
Both stress tests run on seeds 0–9.

## S1: camera pitched down 5° (`--cam-pitch-deg 5`; the brain is not told)

**What breaks:** ground-contact ranging assumes a level camera. A floor point that is truly θ below the horizon
now appears θ − 5° below the optical axis. The brain therefore over-estimates range:
`d_est = h / tan(θ − 5°)` with `θ = atan(h / d_true)`.

**Prediction 1: the robot stops too close.** It servos until `d_est = 1.0 m`, i.e. until the feet appear
atan(0.3/1.0) = 16.7° below the axis. That means θ = 21.7°, so `d_true = 0.30 / tan(21.7°) ≈ 0.75 m`.
**Final range ≈ 0.75 m (error ≈ −0.25 m), outside the ±0.2 m band. Trials that reach VERIFY fail on `range`.**
Heading is unaffected (pitch does not change horizontal bearing much), so heading error stays around 1°.

**Prediction 2: far targets get no range at all.** For `d_true > 0.30 / tan(5°) ≈ 3.4 m`, the feet appear *above* the
image centre row, `range_ground` returns None, and the detection never reaches the tracker. Targets first seen
beyond about 3.4 m are only confirmed once exploration happens to bring the robot closer. Expect **some extra timeouts**
on seeds where the chair starts far away.

**Overall prediction: success 0–1 / 10. Most failures `range` (stopped at about 0.75 m), 1–3 `timeout`. Wrong targets 0.
Collisions 0–1.** The 0.75 m stop puts the robot centre only about 0.37 m from the chair's front edge, so the safety
layer should still keep it off the chair.

## S2: detector slowed to 2 Hz (`--detector-hz 2`, i.e. YOLO runs every 5th tick)

**What breaks:** fewer measurements per second everywhere.
* Search: during a spin at 0.6 rad/s, the chair stays in the 69° FOV for about 2 s, which is only about 4 detector frames instead of
  about 20. CONFIRM_HITS = 3 still fits, but occlusion or a missed frame can cost a second 10 s spin. **Time to confirm
  +1–10 s.**
* Final approach: FINAL counts "in tolerance" per control tick while the newest measurement is less than 0.6 s old, so it
  can still finish (the same measurement is reused across ticks).
* **VERIFY is the weak point.** It waits 0.5 s and then demands **≥ 2 fresh in-tolerance frames inside those 0.5 s**.
  At 2 Hz, at most 1 frame arrives in 0.5 s. So VERIFY should fail every time and bounce back to FINAL in a loop.

**Overall prediction: success drops to 0–2 / 10, failures mostly `timeout` (robot parked near 1.0 m, cycling FINAL ↔ VERIFY).
Wrong targets 0, collisions 0. Loop mean time drops (YOLO runs on only 1/5 of ticks), and the loop stays at 10 Hz.**
If this happens, the fix is to make VERIFY's window depend on the detector rate (e.g. wait for 2 detector frames, not 0.5 s).
