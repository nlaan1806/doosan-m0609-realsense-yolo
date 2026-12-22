#!/usr/bin/env bash
set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

source /opt/ros/humble/setup.bash
[ -f "$ROOT/install/setup.bash" ] && source "$ROOT/install/setup.bash"

colcon test --event-handlers console_direct+
colcon test-result --verbose
