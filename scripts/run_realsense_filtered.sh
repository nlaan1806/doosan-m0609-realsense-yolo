#!/usr/bin/env bash
set -eo pipefail

WS="${DATN_V2_WS:-$HOME/datn_v2_ws}"
NODE="/camera/camera"
DEPTH_TOPIC="/camera/camera/aligned_depth_to_color/image_raw"

# ROS setup files are not safe under nounset.
set +u
source /opt/ros/humble/setup.bash
if [[ -f "$WS/install/setup.bash" ]]; then
  source "$WS/install/setup.bash"
fi
set -u

echo "=============================================="
echo "DATN V2 - D435 FILTERED REALSENSE V2"
echo "Safe enable order: configure -> d2d -> spatial/temporal -> disparity LAST"
echo "=============================================="

ros2 launch realsense2_camera rs_launch.py \
  align_depth.enable:=true \
  enable_color:=true \
  enable_depth:=true \
  depth_module.depth_profile:=848x480x30 \
  rgb_camera.color_profile:=848x480x30 &
CAM_PID=$!

cleanup() {
  if kill -0 "$CAM_PID" 2>/dev/null; then
    kill -INT "$CAM_PID" 2>/dev/null || true
    wait "$CAM_PID" 2>/dev/null || true
  fi
}
trap cleanup INT TERM EXIT

echo "[WAIT] Waiting for $NODE ..."
READY=0
for _ in $(seq 1 80); do
  if ros2 node list 2>/dev/null | grep -Fxq "$NODE"; then
    READY=1
    break
  fi
  sleep 0.25
done

if [[ "$READY" -ne 1 ]]; then
  echo "[FAIL] $NODE did not appear."
  exit 1
fi

echo "[OK] $NODE is ready."
sleep 1

set_param() {
  local name="$1"
  local value="$2"
  echo "[SET] $name = $value"
  ros2 param set "$NODE" "$name" "$value"
}

# Keep processing blocks disabled while setting numeric values.
set_param decimation_filter.enable false
set_param hole_filling_filter.enable false
set_param disparity_filter.enable false
set_param disparity_to_depth.enable false
set_param spatial_filter.enable false
set_param temporal_filter.enable false

# Numeric configuration first.
set_param spatial_filter.filter_magnitude 5
set_param spatial_filter.filter_smooth_alpha 0.25
set_param spatial_filter.filter_smooth_delta 20
set_param spatial_filter.holes_fill 0

set_param temporal_filter.filter_smooth_alpha 0.10
set_param temporal_filter.filter_smooth_delta 20
set_param temporal_filter.holes_fill 3

# IMPORTANT:
# Enable disparity->depth BEFORE enabling the disparity transform.
# This avoids exposing DISPARITY32 as the ROS output while the chain is half-configured.
set_param disparity_to_depth.enable true
set_param spatial_filter.enable true
set_param temporal_filter.enable true
set_param disparity_filter.enable true

sleep 2

echo
echo "========== ACTIVE FILTER CONFIG =========="
for p in \
  decimation_filter.enable \
  disparity_filter.enable \
  spatial_filter.enable \
  spatial_filter.filter_magnitude \
  spatial_filter.filter_smooth_alpha \
  spatial_filter.filter_smooth_delta \
  spatial_filter.holes_fill \
  temporal_filter.enable \
  temporal_filter.filter_smooth_alpha \
  temporal_filter.filter_smooth_delta \
  temporal_filter.holes_fill \
  disparity_to_depth.enable \
  hole_filling_filter.enable
do
  printf "%-44s : " "$p"
  ros2 param get "$NODE" "$p" | tr '\n' ' '
  echo
done
echo "=========================================="

echo
echo "========== DEPTH OUTPUT CHECK =========="
if timeout 8 ros2 topic echo "$DEPTH_TOPIC" --once --field encoding 2>/dev/null | grep -q "16UC1"; then
  echo "[PASS] aligned depth encoding = 16UC1"
else
  echo "[WARN] Could not confirm 16UC1 automatically."
  echo "       Check manually:"
  echo "       ros2 topic echo $DEPTH_TOPIC --once --field encoding"
fi

if timeout 8 ros2 topic echo "$DEPTH_TOPIC" --once --field width 2>/dev/null | grep -q "848"; then
  echo "[PASS] aligned depth width = 848"
else
  echo "[WARN] Could not confirm aligned depth width=848 automatically."
fi
echo "========================================"

echo
echo "[READY] D435 filtered depth is running."
echo "[READY] Start Vision V2 in another terminal."
echo "[READY] Keep this terminal open."

wait "$CAM_PID"
