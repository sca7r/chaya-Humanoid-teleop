# Where Chhaya is

A checkpoint, written 2026-08-30. Read this first if you are coming back to
the project cold, or after something got broken and you want to know what
"working" looked like.

## What works right now

Both of Chhaya's arms (an **OpenArm v2.0**) move in RViz, driven by the operator's own
body through a webcam. One command:

```sh
./scripts/rviz.sh                                        # body tracking
PROFILE=configs/openarm_hands.toml ./scripts/rviz.sh     # hand tracking
```

238 tests pass with no camera, no model download and no robot attached.

## The two ways it can be driven

| Profile | Tracker | What drives the arm |
|---|---|---|
| `configs/openarm.toml` | body | Your shoulder and elbow angles are copied onto the robot's. **No inverse kinematics** - your joint angles are the answer. |
| `configs/openarm_hands.toml` | hands | Palm position becomes a workspace target, solved by 2-link IK. Pinch closes the gripper. |

Three axes are live on the body path: shoulder forward/back (`joint1`),
shoulder sideways (`joint2`), elbow (`joint4`). `joint3`, the axial rotation
of the upper arm, is pinned at zero - see "what is not done" below.

## Things that were hard-won, and must not be quietly undone

Every one of these was a real bug, found by trying it rather than by reading
the code. They are all pinned by tests; if a test named below starts failing,
this is what it is protecting.

**The two arms are mirror images.** OpenArm's left `joint1` has URDF axis
`0 1 0` and travel -200..80; the right has `0 -1 0` and -80..200. The same
commanded angle swings one arm forwards and the other backwards. The `-`
prefix in the profile's `--arm` binding is what corrects it. Measured through
TF, not assumed. `test_a_mirrored_arm_gets_the_opposite_joint_sign`.

**The sideways joint is NOT mirrored.** `joint2` at +40 degrees sends *both*
hands to the robot's right, so its sign comes from which way the operator's
arm actually points, not from a per-arm flag.

**Mirroring the preview does two things at once.** The frame is flipped so the
operator can steer by it, which (a) makes MediaPipe relabel the arms and (b)
reverses the lateral axis of the measured body. Correcting only (a) leaves
sideways motion inverted while forward and back stay correct - which is
exactly how it presented. `test_a_mirrored_preview_does_not_reverse_sideways_motion`
drives the same synthetic operator down both paths and demands identical
joints.

**The chest faces -z.** MediaPipe's z grows away from the camera. Getting this
backwards inverts every forward/back command. `test_the_chest_faces_the_camera`.

**An arm raised overhead used to fling the robot round.** `atan2` returns
(-pi, pi], so passing vertical flips pitch from +178 to -178 - a 356 degree
command for a 4 degree movement. Unwrapped against the previous frame.
`test_an_arm_raised_overhead_does_not_jump_a_full_turn`.

**Joint limits are the only guard on the body path.** There is no IK and no
workspace, so nothing else stands between the operator's range and the
robot's. A human elbow folds to about 150 degrees; OpenArm's stops at 140, so
this clamp fires in normal use.

## What was tried and rejected

**Dropping MediaPipe's depth.** A photo of someone with provably straight arms
made the depth channel look useless (26.6 degrees of elbow bend against a true
0). Generalising that to every angle was wrong. A limb cannot change length,
so limb-length constancy tests depth without needing ground truth - and adding
depth makes length *more* constant, not less (right forearm 9.9% variation in
3-D against 8.5% in the image plane; left forearm 9.9% against 16.3%). All
angles are now measured in full 3-D.

**Rebuilding depth from a learnt limb length.** Solving `sqrt(L^2 - p^2)` for
how far a foreshortened limb must reach into the screen is exact in theory and
was the worst of the three methods in practice - it needs both the length and
the sign of the depth to be right, and an over-estimated length or a flipped
sign becomes tens of degrees. Frame-to-frame jitter at p95: 40.6 degrees,
against 7.3 for the built-in depth. Built and deleted.

**Two attempts at the geometrically correct scale.** The runtime's own check
says `torso_m = 0.646`, and it is right: at that value the shoulders
reconstruct to within 0% of an independently measured width and limbs stop
exceeding their own length (46% clamped falls to 14%). It was also worse to
drive, twice, and is not what ships.

At 0.771 limbs reconstruct longer than possible, the depth solve clamps flat,
and that clamping acts as a deadzone - wrong depth, but steady. At 0.646 the
length constraint is live everywhere, and `cos t = p*s/L` being flat at t = 0
turns a 1% landmark wobble into about 5 degrees of invented lean near rest.
Correct and twitchy lost to wrong and smooth, which for a thing a person
operates is a defensible trade.

*Heavier filtering* (`euro_min_cutoff` 0.4, `euro_beta` 0.06,
`max_joint_speed` 1.5) was the first fix tried, on the reasoning that a One
Euro filter smooths hardest exactly where this error lives. Driving it was
worse. The noise was never in a frequency band a filter could isolate - it was
the constraint being asked a question it cannot answer, and filtering a wrong
answer only makes it arrive late.

*A lean-dependent hybrid* was the second: MediaPipe's depth below 20 degrees of
lean, the measured length above 35, cross-faded between, since the two fail in
opposite places. Blended on the depth along the ray, so the reconstruction
stayed on the observed pixel whatever the weighting. Built, tested (four tests,
all passing) and removed - driving it was not better either. If it comes back,
the shape of it is in this file's history.

What none of this touched: the lens is still measured, `torso_m` is still only
a trunk, and distance is still solved per frame. The residual problem is the
constraint's sensitivity near the image plane, which is a property of the
method rather than of any number in the profile.

## Depth without a phone: measured limb lengths

`--depth lengths` rebuilds the missing axis by trigonometry instead of asking
MediaPipe for it. Driven live against RViz on 2026-08-30 and calibrated to one
operator. `src/vision_teleop/lengths.py`, tested in `tests/test_lengths.py`.

Four things were got wrong first and are now pinned by tests. Each was found by
running it and reading the recorded joint angles, not by reading the code.

**The trunk is the ruler.** Pixels become metres through one known distance.
The shoulders were the first choice and are wrong: a 30 degree turn shrinks the
shoulder span 13 percent while a vertical trunk does not move. With the
shoulders as ruler, a small turn inflated the scale until every limb measured
longer than possible, the depth clamped flat, and the far arm sat on its joint
limit for 89 percent of a session. Which arm broke depended on which way the
operator faced. `test_a_turned_operator_keeps_the_scale`.

**The config wants landmark distances, not tape measurements.** On the operator
calibrated against, the camera reads the forearm at 0.293 m where the tape says
0.25, and hip to shoulder at 0.649 m where the tape says 0.35. Tape numbers
make every limb look short, and the only way a solver can explain a short limb
is lean, so it invented 50 to 70 degrees of it and joint1 sat at a median of
+70 degrees while the operator stood still. `tools/measure_body.py` measures
the right numbers from a ten second T-pose.

**The shoulders are placed on the turn the operator is actually standing at.**
Both at one depth is a flat card; a 30 degree turn puts one shoulder 0.10 m
nearer the lens than the other, 30 percent of an upper arm, and an arm starting
in the wrong place has no solution at all. The turn is recovered from the known
shoulder width and the two rays, hips following scaled by their own width. The
direction of that turn comes from MediaPipe's z, and getting that sign backward
doubles the error instead of removing it.

**Which way a limb leans cannot be seen.** The quadratic has two roots and the
image is identical either way. MediaPipe picks the root and the tape sets the
distance. Tested against a depth channel three times too large: no change.

The cost, honestly: `cos θ = p·s / L` is flat at θ = 0, so a 1 percent landmark
wobble is 5 degrees of angle error at 5 degrees of lean, and 0.3 degrees at 60.
Reaching at the lens is excellent, arms hanging or straight out sideways
twitches. A scale 5 percent wrong reads as 18 degrees of lean everywhere. The
session watches 60 frames of a properly visible body and then says how far off
the numbers are and what to change them to.

Next on this path, if the twitch proves unusable: use the length constraint
only beyond about 25 degrees of lean and MediaPipe's depth below it, since the
two fail in opposite places.

## Measuring the lens instead of guessing it

`tools/calibrate_camera.py` solves the pinhole model from a chessboard, and
`--calibration <file>` hands the result to the depth reconstruction. Written
2026-08-30. Tested against a synthetic pinhole camera in `tests/test_lengths.py`;
**not yet run against the HP webcam**, so nothing below is a live result.

The reason it is worth having is one number. Uncalibrated, the focal length is
inferred as `trunk_on_screen * standoff / torso_m`, which makes `torso_m` do
two jobs: your trunk, and a stand-in for the lens. The lens wins. That is why
`configs/openarm.toml` carries `torso_m = 0.649` for an operator whose trunk is
nowhere near 65 cm - the extra 30% is the camera, hiding inside an anatomy
number.

**Which unknown the trunk solves has to flip.** This is the part that is easy
to get backwards, and getting it backwards is a regression that looks like an
improvement. Uncalibrated, `focal` is proportional to `standoff_m`, so in
`X = rx / focal * standoff` the standoff *cancels* - it is worth a couple of
degrees of perspective and nothing more. Drop a measured focal length in while
still trusting a configured standoff and that cancellation stops: a distance
nobody measured becomes a proportional scale error on every limb. So with a
calibration the trunk solves the *distance*, per frame, and `standoff_m` is not
read at all. `test_a_calibrated_run_does_not_care_what_standoff_was_configured`.

Two consequences worth knowing:

* **`torso_m` must be re-measured after calibrating, and NOT with the T-pose
  tool.** This is the trap the session actually fell into. `measure_body.py`
  reads the trunk span off the image, so a hip landmark placed slightly low
  makes the trunk measure long - and the hips are exactly the landmarks that
  fail. It reported 0.771. Driving the arms live, the runtime found 46% of
  limbs reconstructing 1.19x longer than they can possibly be and asked for
  0.646; a previous session had independently settled on 0.649. Set it to what
  the runtime says. Everything else the T-pose measures is sound - shoulder
  width reconstructs to within 0% - because only the torso depends on a hip.
* **The operator can walk about.** Distance is solved every frame rather than
  promised once, so stepping towards the camera no longer stretches the
  reconstruction. `test_an_operator_who_walks_towards_the_camera_keeps_their_shape`.

Intrinsics belong to a lens *at a resolution* - `cx` and `cy` are pixel
positions - so the file records what it was measured at and the teleop warns
rather than silently rescaling. Calibrate at the resolution you teleoperate at.

## What is not done

- **`joint3`, the upper arm's axial rotation**, is pinned at zero. The
  literature handles this with the SEW swivel angle - rotating the elbow about
  the shoulder-to-wrist line. Doing it would make the elbow *position* match,
  not just the hand direction.
- **No gripper on the body path.** The jaws are parked open. The hand path has
  a working pinch-driven gripper.
- **Depth is still estimated, not measured.** This is the root of most of what
  remains. A calibrated lens removes the *lens* from the estimate; it does not
  give the camera depth perception. The limb-length trigonometry, and its
  flatness at small lean angles, are unchanged.
- **14% of limbs still reconstruct longer than configured**, down from 46%
  before torso_m was corrected. Under the 25% threshold that warns, but not
  zero: the remaining excess is landmark noise on peak frames.
- **One arm drops out on 9% of frames and the hips on 11%.** Measured with a
  visibility probe: one elbow and wrist fall from 0.98 confidence to 0.06 in
  bursts, while the other arm never goes below 0.82. That asymmetry is the
  scene - dark sleeves against a dark curtain on one side - not the code.

## Removed on purpose

The iPhone LiDAR path (`--source record3d`) was written, tested against a
synthetic depth camera, and deleted before it ever saw a phone. It was the
right call to stop carrying it: a second camera source, a deprojection stage
and a whole module of code, none of it exercised by anything real. The design
notes are in this file's history if it comes back.

## Getting back to a known-good state

```sh
git log --oneline          # this checkpoint is the first commit
git status                 # what has changed since
git stash                  # park changes without losing them
git checkout -- .          # throw changes away and return here
```

The vendored `*-main/` directories and `.venv/` are deliberately not tracked.
`.ros_ws/` is rebuilt automatically by `scripts/rviz.sh` on first run.
