# Changelog

## Unreleased

### Added

- `--joint1/--no-joint1` and the same for joints 2 and 3 (`joint1_enabled` in a
  profile): switch one joint of the body path off and it parks at zero, so the
  arm can be brought up an axis at a time.
- The tracked skeleton is drawn over the operator on the body path, so what the
  robot is copying can be checked by eye.
- `--depth lengths`: depth rebuilt by trigonometry from limb lengths you
  measured (`--upper-arm`, `--forearm`, `--shoulder-width`, `--standoff`)
  instead of estimated by MediaPipe, whose depth then decides only which way a
  limb leans, not how far. `--torso` is a second known distance that checks the
  first: a mis-measured shoulder width silently rescales everything, so the
  session reports the width it should have been.
- `--config profile.toml`: session profiles in TOML, loaded as argparse
  defaults so an explicit flag still overrides the file. Unknown keys are an
  error rather than a silent fallback to the default. Example in
  `configs/so101.toml`.

### Removed

- `HandMapper.home_command_target`, which nothing called.

### Changed

- Minimum Python is now 3.11 (`tomllib`).

## 0.1.0

First release.

### Added

- MediaPipe hand tracking with automatic, retrying model download and a
  context-managed wrapper.
- Scale-invariant hand measurement: palm centre, pinch distance and finger curl,
  all expressed in palm widths so they hold as the operator moves towards or
  away from the camera.
- Three-stage noise filtering (landmark EMA, a One Euro filter on the mapped
  target, and a post-IK joint rate limiter) plus a target dead band and a
  Schmitt trigger on the gripper.
- 2-link planar forward and inverse kinematics with both elbow branches,
  workspace-annulus clamping and joint limits.
- Fist-to-clutch, so the operator can recentre their hand without the arm
  following.
- Engagement handshake, handedness filter, hand-loss watchdog with a park-at-home
  fallback, and a park-on-exit guarantee.
- `ArmBackend` interface with a mock backend and a LeRobot follower adapter
  supporting SO-101, SO-100 and Koch arms across lerobot 0.3 and 0.4 layouts.
- Operator overlay: tracked skeleton, live input region, and a scale drawing of
  the commanded arm pose with workspace, reach limits and gripper state.
- CSV command recording, and `tools/dry_run.py` for running the whole pipeline
  from a scripted hand with no camera and no robot.
- 153 tests covering the control path end to end without hardware.

### Notes

- Default workspace and home pose were chosen by sweeping the reachable set for
  the default 120 mm links; every point of the default rectangle solves without
  clamping.
- The LeRobot backend has not yet been run against a physical arm.
