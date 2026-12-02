#!/usr/bin/env bash
# Start the rollout-eval app on the station laptop with the right options:
#     ~/rwr_humble_ws/rollout.sh                          # (symlink to this file)
#     ~/rwr_humble_ws/rollout.sh --mock                   # UI dry run, no ROS / robot
#     ~/rwr_humble_ws/rollout.sh --rollouts 20 --task "blue cube, left"
# Extra arguments are passed to rollout_eval.py (see --help). Checks before starting:
#   - the ORCA hand on this laptop's USB -> --hand laptop, otherwise --hand mac
#   - no other ros2 launch holding the cameras, both OAK-D cameras connected, disk space (no robot connection)
# Robot bring-up stays manual: Franka Desk (unlock, Activate FCI), then restart_arm.sh -> ARM UNDER CONTROL.
# The app itself refuses live rollouts unless the arm is under control (Franka check).
set -uo pipefail
WS="$(cd -- "$(dirname -- "$(readlink -f -- "$0")")/../../../.." && pwd)"
[ -f "$WS/pixi.toml" ] || WS="$HOME/rwr_humble_ws"
cd "$WS" || { echo "workspace $WS not found"; exit 1; }

warn() { printf '\033[33m! %s\033[0m\n' "$*"; }
fail() { printf '\033[31m✗ %s\033[0m\n' "$*"; exit 1; }
ok() { printf '\033[32m✓ %s\033[0m\n' "$*"; }

MOCK=0; HAND_GIVEN=0
for a in "$@"; do
  case "$a" in --mock) MOCK=1;; --hand|--hand=*) HAND_GIVEN=1;; -h|--help) exec pixi run ros2 run experiments rollout_eval.py --help;; esac
done

ARGS=()
if [ $HAND_GIVEN = 0 ]; then
  if ls /dev/serial/by-id/ 2>/dev/null | grep -q ORCA; then
    ok "ORCA hand on this laptop's USB -> --hand laptop"; ARGS+=(--hand laptop)
    for p in /dev/serial/by-id/*ORCA*; do
      [ -r "$p" ] && [ -w "$p" ] || warn "no read/write access to $p (dialout group or udev rule)"
    done
  else
    warn "no ORCA hand on this laptop's USB -> --hand mac (the other computer must run mac_hand.sh)"
  fi
fi

if [ $MOCK = 0 ]; then
  pgrep -af "ros2 launch" | grep -v pgrep && fail "another ros2 launch is running (it holds the cameras): stop it first"
  CAMS=$(lsusb | grep -ci 03e7); [ "$CAMS" -ge 2 ] && ok "$CAMS OAK-D cameras" || warn "only $CAMS OAK-D camera(s) connected, need 2"
  FREE=$(df -BG --output=avail "$WS/data" 2>/dev/null | tail -1 | tr -dc 0-9)
  [ "${FREE:-0}" -ge 15 ] && ok "${FREE} GB free" || warn "only ${FREE:-?} GB free: recording stops below 15 GB"
  # No FCI port probe here: never open a connection to the robot (172.16.0.6:1337) while the NUC controller holds
  # it. The app's Franka line shows whether the arm is under control.
fi

exec pixi run ros2 run experiments rollout_eval.py "${ARGS[@]}" "$@"
