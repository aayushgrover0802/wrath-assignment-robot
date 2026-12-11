#!/usr/bin/env bash
# Stage 0: print everything the later stages depend on. Paste the output back.
echo "== GPU ==";   nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || echo "nvidia-smi not found"
echo "== OS ==";    (lsb_release -ds 2>/dev/null || grep PRETTY /etc/os-release)
echo "== CPU ==";   lscpu | grep 'Model name' | sed 's/  */ /g'; echo "cores: $(nproc)"
echo "== ROS 2 =="; ls /opt/ros 2>/dev/null; echo "ROS_DISTRO in this shell: ${ROS_DISTRO:-<not sourced>}"
echo "== system python =="
python3 -c "import sys; print('python', sys.version.split()[0])"
for m in numpy cv2 matplotlib pybullet onnxruntime ultralytics torch; do
  python3 -c "import $m; print('$m', getattr($m,'__version__','?'))" 2>/dev/null || echo "$m MISSING"
done
