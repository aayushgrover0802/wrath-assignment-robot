# usage: source scripts/env.sh   (from the repo root, in every new terminal)
# Order matters: ROS first (adds rclpy to PYTHONPATH), then the venv (its python/pip first on PATH).
source /opt/ros/humble/setup.bash
source "$(dirname "${BASH_SOURCE[0]}")/../.venv/bin/activate"
echo "[env] ROS_DISTRO=$ROS_DISTRO  python=$(which python)"
