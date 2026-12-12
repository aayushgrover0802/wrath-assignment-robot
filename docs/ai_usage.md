# AI usage

I used Claude as a coding assistant on this project, mostly to write code faster and to help debug from logs. I also used it to tidy up
the docs. The decisions about what to build and what to cut were mine:
- PyBullet and ROS 2
- the venv setup
- cutting scope to fit the time
- fine-tuning the detector after the pretrained one failed

I ran every stage, test and batch myself on my laptop, checked the outputs before each commit, and the stage-by-stage history in git shows how it
came together. Ultralytics was used to fine-tune YOLO11n.

Places where the AI suggestion was wrong, and how I caught it:

1. **The detector.** The first version assumed the COCO-pretrained `chair` class would be enough. The offline test showed a recall of 0.26 on
   the simulated chairs, with nothing found beyond 4 m. I fine-tuned on auto-labelled simulator frames, which brought recall to 0.96.
2. **The safety layer.** It stopped the robot for a box that was next to it, not in front of it. Seed 7 timed out 1.8 m from the chair. I found
   the problem by printing the closest LiDAR return each tick (0.21 m to the side), and changed the check to only count returns ahead of the robot.
3. **Collision detection.** It only used PyBullet contacts and reported no collision with the robot standing under a chair seat. A test with the
   robot placed on the chair showed this, so I added a footprint overlap check.
4. **The VERIFY step.** It assumed detections arrive at 10 Hz (2 frames within 0.5 s). Writing the prediction for the 2 Hz detector test
   exposed this, and the test confirmed it (9/10 timeouts with the robot already in position).
5. **The environment.** Installing matplotlib picked up Ubuntu's copy built for NumPy 1, which crashed with my NumPy 2. I pinned `matplotlib>=3.8`
   in the venv to fix it.
