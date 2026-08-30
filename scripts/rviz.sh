#!/usr/bin/env bash
# Chhaya in RViz: camera window, robot model, and the teleop process that
# joins them. No hardware needed.
#
#   scripts/rviz.sh                                   # OpenArm, body tracking
#   PROFILE=configs/openarm_hands.toml scripts/rviz.sh  # OpenArm, hand tracking
#   scripts/rviz.sh --no-joint3 --backend mock        # flags pass straight through
#
# Starts three things and cleans all of them up on exit:
#   robot_state_publisher   joint angles -> TF
#   rviz2                   draws the robot
#   vision-teleop           your body -> /joint_states
#
# Deliberately NOT openarm_description's own display launch: that one starts
# joint_state_publisher_gui, which publishes to /joint_states too and would
# fight this for control of the arms.
#
# Quit with q or Esc in the camera window.
set -eo pipefail   # not -u: ROS setup.bash reads unset variables
cd "$(dirname "$0")/.."

ROS_SETUP=${ROS_SETUP:-/opt/ros/jazzy/setup.bash}
PROFILE=${PROFILE:-configs/openarm.toml}
ARM_WS=${ARM_WS:-$PWD/.ros_ws}
PRESET=${PRESET:-default_bimanual}

# Another robot: point these at its xacro and its own RViz config, and give
# PROFILE a profile whose --arm bindings name that robot's joints.
XACRO=${XACRO:-}
RVIZ_CONFIG=${RVIZ_CONFIG:-}

source "$ROS_SETUP"

# openarm_description has to be on the ament index for its xacro to resolve its
# own package:// mesh paths, so build it once into a workspace beside us.
if [ -z "$XACRO" ]; then
    # Refresh the symlink every time, and judge the workspace by whether the
    # PACKAGE is installed rather than by whether a setup.bash exists. Renaming
    # or moving this checkout leaves the old src symlink dangling and every
    # colcon setup file in place, so the build is skipped and the failure
    # surfaces later as a bare "Package not found".
    mkdir -p "$ARM_WS/src"
    ln -sfn "$PWD/openarm_description-main" "$ARM_WS/src/openarm_description"
    PKG_SETUP=$ARM_WS/install/openarm_description/share/openarm_description/local_setup.bash
    if [ ! -f "$PKG_SETUP" ]; then
        echo "Building openarm_description into $ARM_WS (one time)..."
        (cd "$ARM_WS" && colcon build --symlink-install)
    fi
fi
[ -f "$ARM_WS/install/setup.bash" ] && source "$ARM_WS/install/setup.bash"

if [ -z "$XACRO" ]; then
    SHARE=$(ros2 pkg prefix openarm_description)/share/openarm_description
    XACRO=$SHARE/assets/robot/openarm_v2.0/urdf/openarm_v20.urdf.xacro
    RVIZ_CONFIG=${RVIZ_CONFIG:-$SHARE/rviz/bimanual.rviz}
    XACRO_ARGS=(robot_preset:="$PRESET")
else
    # A robot of your own: configs/teleop.rviz is a bare RobotModel view, which
    # is enough to see it move.
    RVIZ_CONFIG=${RVIZ_CONFIG:-configs/teleop.rviz}
fi

echo "Building URDF from $(basename "$XACRO")"
URDF=$(xacro "$XACRO" "${XACRO_ARGS[@]}")

pids=()
cleanup() { kill "${pids[@]}" 2>/dev/null || true; }
trap cleanup EXIT INT TERM

ros2 run robot_state_publisher robot_state_publisher \
    --ros-args -p robot_description:="$URDF" &
pids+=($!)

rviz2 ${RVIZ_CONFIG:+-d "$RVIZ_CONFIG"} &
pids+=($!)

sleep 3   # let RViz subscribe before the first joint state goes out
echo "Teleop profile: $PROFILE"
# src on the path explicitly. The editable install in .venv records an absolute
# path, so renaming or moving this checkout silently breaks "-m vision_teleop"
# long after everything else still works.
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
exec .venv/bin/python -m vision_teleop --config "$PROFILE" "$@"
