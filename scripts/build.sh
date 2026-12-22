#!/usr/bin/env bash
set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

source /opt/ros/humble/setup.bash

colcon build --symlink-install

echo
echo "BUILD PASS"
echo "source $ROOT/install/setup.bash"
