# AI usage note

**Tools.** Claude (Anthropic) as a pair-programmer, used stage by stage: planning the architecture, writing first drafts of
every module and script, debugging from logs I pasted back, and drafting these docs. Ultralytics was used to fine-tune YOLO11n.
I ran everything on my machine, checked each stage before committing it, and chose what to keep. The commit history shows the order.

**Where the AI was wrong or misleading, and how I found out:**
1. **"COCO's `chair` class is enough, no training needed."** That was the AI's starting assumption in `core/detector.py`. The offline test
   (`eval/offline_eval.py`) showed red-chair recall of **0.26**, with nothing detected beyond 4 m. Fine-tuning on auto-labelled sim frames raised it to 0.96.
2. **A safety layer that blocked the robot.** The first version treated a box *beside* the robot as "in front" (corridor too wide, steep
   side beams included). Seed 7 timed out 1.8 m from the chair. Per-tick debug prints of the closest LiDAR return
   (lateral 0.21 m, beside the robot) showed it. The fix: only returns in front of the body count.
3. **Collision check.** The first check used only PyBullet contacts and reported "no contact" with the robot standing *under* a chair seat (0.26 m robot,
   0.40 m seat). A test that placed the robot on the chair caught it, and footprint overlap was added.
4. **A timing assumption in VERIFY** (it requires 2 frames in 0.5 s). Nobody spotted it in review. It was found by writing the stress-test prediction for
   "detector at 2 Hz" and then confirmed by the test (9/10 timeouts, all parked at 1.03–1.07 m).
5. **The environment:** the suggested `pip install matplotlib` picked up Ubuntu's NumPy-1 build, which crashed with NumPy 2. Fixed by pinning
   `matplotlib>=3.8` in the venv.
