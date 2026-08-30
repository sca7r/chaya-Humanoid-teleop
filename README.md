# Chhaya

Chhaya is a bimanual robot that copies what your arms do, watched by a single
webcam. The name is Hindi for shadow, which is the job: it stands behind you
and follows, a step late and never leading.

No gloves, no markers, no leader arm, no depth camera. One ordinary webcam and
a laptop. `vision-teleop` is the Python package that drives it.

There are two ways to control it, and they work quite differently:

**Body tracking.** A camera watches your shoulders and elbows, and the robot
copies the angles it measures. Your shoulder angle is the robot's shoulder
angle. There is no inverse kinematics anywhere on this path, because there is
nothing to solve: your joint angles are already the answer.

**Hand tracking.** A camera watches your palm. Where the palm sits in the frame
becomes a target point in the arm's workspace, and a two-link inverse
kinematics solver works out the joints that reach it. Pinching your fingers
closes the gripper, and making a fist clutches out so you can reposition your
hand the way you lift a mouse.

Both paths end at the same place, an `ArmCommand`, which a backend turns into
motor writes, ROS joint states, or lines printed on a terminal.

## What state this is in

| Part | State |
|---|---|
| Hand tracking, smoothing, pinch and fist detection | Working |
| Two-link analytic IK with workspace and joint clamping | Working |
| Body tracking, three axes per arm | Working, driven live against RViz |
| Engagement handshake, tracking-loss watchdog, rate limiting | Working |
| Mock backend, CSV recording, dry-run harness | Working |
| ROS 2 backend publishing `/joint_states` | Working, drives OpenArm v2.0 in RViz |
| LeRobot follower backend (SO-101, SO-100, Koch) | Written and unit tested against the LeRobot interface, never run on hardware |
| Per-joint switches, tracked skeleton overlay | Working |
| Depth from measured limb lengths (`--depth lengths`) | Working, driven live, see the caveats below |
| Camera calibration from a chessboard | Working, measured against a real webcam |

252 tests pass with no camera attached, no model downloaded and no robot on the
bench.

## The stack

Nothing here is exotic, and that is deliberate. Every dependency is one that
either does something genuinely hard or was already going to be installed.

| Piece | What it does here | Why this one |
|---|---|---|
| **MediaPipe** 0.10 | Pose Landmarker gives 33 body landmarks per frame, Hand Landmarker gives 21 per hand. Both run on CPU in real time. | The only part of this that needs a neural network. The `lite` pose model is used on purpose: measured against a photo of somebody with provably straight arms, `full` and `heavy` report the elbow just as wrongly (29 and 28 degrees of bend against a true zero) and `heavy` costs 212 ms a frame to do it. |
| **OpenCV** 4.x | Camera capture, the operator overlay, and the chessboard calibration. | Already needed for capture, and its `calibrateCamera` is the reference implementation of the thing we would otherwise be writing badly. |
| **NumPy** | Array handling behind OpenCV. | Comes with the above. |
| **ROS 2** (developed on Jazzy) | `robot_state_publisher` turns joint angles into TF, RViz draws the URDF at those angles. Optional. | It is how the robot model is described and drawn. Imported lazily, so the package installs and tests without it. |
| **LeRobot** 0.3 or 0.4 | Optional backend for SO-101, SO-100 and Koch follower arms. | Its `Robot` interface is a good shape to target, and targeting it means the same code drives several arms. |
| **tomllib** (standard library) | Session profiles. | In the standard library since 3.11, which is why that is the minimum version. |
| **pytest** | 252 tests, none of which need hardware. | |

The whole control path, everything between "here are some landmarks" and "the
backend has been written to", depends on none of these. `geometry.py` has no
third-party imports at all. MediaPipe and OpenCV are imported inside the
functions that need them, so the maths stays testable on a machine with neither
installed.

## Getting it running

You need Python 3.11 or newer and a webcam.

```sh
git clone <this-repo> chhaya
cd chhaya

python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

The MediaPipe models, about 6 MB each, download on first run and cache in
`~/.cache/vision-teleop/`. Point `VISION_TELEOP_CACHE` somewhere else if you
would rather they lived elsewhere.

One practical note: an editable install records an absolute path, so if you
rename or move the checkout, `pip install -e .` again. `scripts/rviz.sh` puts
`src` on `PYTHONPATH` itself so it survives that, but `python3 -m vision_teleop`
run directly will not.

Try it with nothing attached:

```sh
python3 -m vision_teleop --backend mock
```

The mock backend prints what it would have sent. You get a camera window with
your tracked hand drawn on it and a scale drawing of the arm pose being
commanded, including the workspace rectangle and the reach limits. Press `q` or
`Esc` to quit and space to engage or disengage.

## Driving the OpenArm in RViz

This is the setup the project is developed against, and it needs no hardware
beyond a webcam. One command starts a robot state publisher, RViz, and the
teleop process, and cleans all three up when you quit:

```sh
./scripts/rviz.sh
```

Both arms of an OpenArm v2.0 follow your shoulders and elbows. Three axes are
live per arm: the shoulder swinging forward and back, the shoulder swinging out
sideways, and the elbow. The first run builds `openarm_description` into a
colcon workspace at `.ros_ws/`, which takes a minute; after that it starts in a
few seconds.

To drive the same robot with hand tracking instead:

```sh
PROFILE=configs/openarm_hands.toml ./scripts/rviz.sh
```

You need ROS 2 sourced and a copy of `openarm_description` beside the project.
Set `ROS_SETUP` if your ROS lives somewhere other than
`/opt/ros/jazzy/setup.bash`.

## Setting it up for your camera and your body

Two calibrations, in this order. Both are one-off. Skipping them still works,
but the numbers in `configs/openarm.toml` are for one particular operator and
one particular webcam, and they will not be yours.

### 1. Measure the lens

```sh
make calibrate-camera
```

Print a chessboard (the standard OpenCV `pattern.png` is 10 by 7 squares, which
is 9 by 6 inner corners), tape it to something rigid and flat, and hold it up.
Press space each time the overlay turns green, and it solves and saves itself
after fifteen views.

Vary the angle rather than sliding the board around. Fifteen views held flat and
square to the lens are the same equation fifteen times over, and the solver
cannot separate focal length from distance out of them. Tilt it toward each
corner of the frame, lean it left, right, top away, bottom away. The reprojection
error cannot detect that problem, because a degenerate set is fitted perfectly,
so the tool measures the angular spread of your views separately and complains
if they were all much the same.

Two more things it checks, both of which produce a confident and wrong answer
otherwise. A board with equal rows and columns can be detected in four
rotations, and OpenCV cannot tell them apart, so the corner ordering flips
between views while the object points stay fixed. Use a board where the two
counts differ. And a view the model cannot fit, usually blurred or captured
while the camera refocused, drags the whole solve; the tool prints per-view
error, drops the outliers, and re-solves without them.

What a good result looks like:

```
  reprojection error   0.930 px
  focal length         fx   791.36   fy   789.24  px
  principal point      cx   672.45   cy   353.82  px  (frame centre is 640.0, 360.0)
```

Want `fx` and `fy` within a few percent of each other, since webcam pixels are
square, `cx` and `cy` near the frame centre, and reprojection error under about
one pixel. Under 0.5 is a good session.

Intrinsics belong to a lens at a resolution, because `cx` and `cy` are pixel
positions. Calibrate at the resolution you teleoperate at. The file records
what it was measured at and the teleop warns rather than silently rescaling.

### 2. Measure yourself

```sh
make calibrate
```

Walk back until your hips are in frame, hold a T-pose, and it prints numbers to
paste into your profile. There is a live preview with a thirty second countdown
before it starts measuring, because you have to launch it and then get across
the room, and the earlier version measured people mid-walk.

Three things it watches, all of which were failures first:

**Your hips must be in frame.** They are the bottom end of the ruler. Stand
close enough to push them past the bottom edge and MediaPipe does not lose them,
it invents them, which is worse because it looks like data.

**Your two arms must match end to end.** A body cannot have two different-length
arms, so any gap is you standing turned. Note that this is measured shoulder to
wrist, not per segment: MediaPipe slides the elbow along the arm by a few
percent, so an upper arm reading short comes with a forearm reading long on the
same side, and both would trip a per-segment check on a body that was perfectly
square. Measured on one operator: 8.9 and 8.2 percent per segment against 0.46
percent on the totals.

**The numbers it prints are landmark distances, not tape measurements.**
MediaPipe does not put its landmarks where a tape naturally goes. The camera
reads one operator's forearm as 0.293 m where the tape says 0.25, and hip to
shoulder as 0.649 m where the tape says 0.35. Feed it tape numbers and every
limb looks shorter than configured, and a solver with a short limb has exactly
one way to explain it, which is lean, so it invents 50 to 70 degrees that is not
there.

### 3. Let the running session correct the trunk

There is one number the T-pose gets wrong, and it is worth knowing why.
`measure_body.py` reads the trunk span straight off the image, so a hip landmark
placed slightly low makes the trunk measure long, and the hips are exactly the
landmarks that fail. It reported 0.771 m on the operator this was built against.

Driving the arms, the runtime found 46 percent of limbs reconstructing 1.19
times longer than they can possibly be and asked for 0.646. A previous session
had independently settled on 0.649. So take `torso_m` from what the running
session tells you, not from the T-pose:

```
46% of limbs measured longer than configured, so their depth reads flat. At the
95th percentile they measure 1.19 times their length, which is the scale being
that much too large: set torso_m = 0.646 (from 0.771).
```

Everything else the T-pose measures is sound. Shoulder width reconstructs to
within 0 percent of what it printed, because only the trunk depends on a hip.

When the numbers agree, the session says so instead of staying quiet:

```
Scale checked over 60 frames: shoulders reconstruct within 0% of the 0.44 m
configured, 14% of limbs clamped. torso_m = 0.646 is consistent.
```

## Where the third dimension comes from

A camera sees two dimensions. Copying a human arm needs three, because reaching
toward the lens has to read as reaching forward rather than as an arm that
shrank. There are three ways to get the missing axis, and the project supports
two of them today.

### MediaPipe's estimate, the default

MediaPipe reports a depth per landmark, guessed from a single image. It is
noisy but unbiased enough to be useful, and it was measured to be the steadiest
of the three methods tried: 1.37 degrees of median frame-to-frame jitter on the
elbow, 7.3 at the 95th percentile.

That is not obvious, and it was worth checking rather than assuming. A
photograph of somebody with provably straight arms makes the depth channel look
useless, reporting up to 26 degrees of elbow bend that is not there. But a limb
cannot change length, so how constant a limb measures is a test of depth that
needs no ground truth, and adding depth makes limbs measure more constant, not
less. Right forearm: 9.9 percent variation in 3D against 8.5 percent in the
image plane. Left forearm: 9.9 percent against 16.3 percent.

### Limb lengths and trigonometry

```sh
python3 -m vision_teleop --depth lengths --config configs/openarm.toml
```

If you know your upper arm is 0.35 m and it only spans 0.20 m on screen, it
must be leaning into or out of the picture, and by how much is arithmetic. This
mode rebuilds depth that way, from numbers you measure once, with MediaPipe
used only to decide which way a limb leans and never how far.

Four things make it work, and each was found by running it and looking at what
came out:

**The trunk is the ruler, not the shoulders.** Something has to convert pixels
into metres, and it has to be a distance you know. Shoulders look like the
obvious choice and are wrong: turn 30 degrees and the shoulder span shrinks 13
percent while a vertical trunk does not change at all. When the shoulders held
this job, a small turn inflated the scale until every limb measured longer than
it possibly could, the depth clamped flat, and one arm sat on its joint limit
for 89 percent of a session.

**The shoulders are placed on the turn you are actually standing at.** Both
shoulders at the same depth is a flat card, and a 30 degree turn puts one
shoulder 0.10 m nearer the camera than the other, which is 30 percent of an
upper arm. An arm that starts in the wrong place has no solution at all. The
turn is recovered from the known shoulder width and the two landmark rays, and
the hips turn with it, scaled by their own width read off the image.

**Reaching toward the camera and away from it look identical**, so the
quadratic has two roots and nothing in the image separates them. MediaPipe's
depth picks the root. It is unreliable as a distance and reliable as a
direction, which is exactly the half of it this needs. Tested with that channel
three times too large and 60 percent too small, the recovered angles do not
move.

**Which unknown the trunk solves depends on whether the lens is measured.** This
is the part that a camera calibration changes, and it has to be got the right
way round. With no calibration the standoff is taken on trust and the trunk
solves the focal length, which quietly makes `torso_m` carry the lens as well as
your body; that is why it has to be set to 0.649 for a trunk that is nowhere
near 65 cm long. Notice what falls out of that: the focal length ends up
proportional to the standoff, so the standoff cancels out of the reconstruction
and is worth a couple of degrees of perspective and nothing more.

With a calibration the lens is known, so the trunk solves the distance instead,
every frame. `torso_m` goes back to being only your trunk, `standoff_m` is not
read at all, and you can walk toward the camera without the reconstruction
stretching. Substituting a measured focal length while still trusting a
configured standoff would have been the trap: that stops the cancellation, and a
distance nobody measured becomes a proportional error on every limb.

### The honest caveat

The relationship is `cos t = p*s / L`, which is flat at `t = 0`, so near the
image plane the inverse is a cliff:

| true lean of the limb | angle error from a 1 percent landmark wobble |
|---|---|
| 5 degrees | 5.0 degrees |
| 10 degrees | 4.1 degrees |
| 30 degrees | 1.0 degrees |
| 60 degrees | 0.3 degrees |

Reaching toward the lens is where this method is excellent and where
MediaPipe's estimate is weakest. Arms hanging down or held straight out
sideways is where it twitches and MediaPipe is fine. A scale that is 5 percent
wrong reads as 18 degrees of lean everywhere.

This has a consequence worth stating plainly, because it decides what ships.
The geometrically correct `torso_m` for the operator this was built against is
0.646, and at that value the shoulders reconstruct to within 0 percent of an
independently measured width. It is also worse to drive. At 0.771 the limbs
reconstruct longer than possible, the depth solve clamps flat, and that clamping
acts as a deadzone: the depth is wrong, but the arms are steady. At the correct
scale the length constraint is live everywhere and every landmark wobble becomes
invented lean near rest. Correct and twitchy lost to wrong and smooth, twice,
and `configs/openarm.toml` ships 0.771. Both attempts to fix it properly are
written up in `STATUS.md`.

## Configuration

Every setting is a command line flag, and any flag can live in a TOML profile
instead. Keys are the long flag name with dashes as underscores, so `--link1`
is `link1` and `--no-mirror` is `no_mirror = true`. Profiles load as argparse
defaults, which means an explicit flag on the command line still wins over the
file. An unknown key is an error rather than a silently ignored line, because a
typo in a joint limit is not something to discover on the robot.

```sh
python3 -m vision_teleop --config configs/so101.toml --deadband 0.004
```

Shipped profiles:

| File | What it drives |
|---|---|
| `configs/openarm.toml` | Chhaya from your body, over ROS 2. The default. |
| `configs/openarm_hands.toml` | Chhaya from your hands, over ROS 2 |
| `configs/so101.toml` | An SO-101 follower over LeRobot |

### Switching joints off

```sh
python3 -m vision_teleop --no-joint3        # sideways shoulder swing parked
```

`joint1` is the shoulder swinging forward and back, `joint2` is the elbow,
`joint3` is the shoulder swinging sideways. A joint switched off is commanded
to zero rather than dropped from the message, so the robot holds a definite
pose instead of whatever it happened to be at. Useful for bringing an arm up one
axis at a time.

### Wiring joints to a real robot

A bimanual robot is described by one `--arm` per side:

```
--arm "Left:-openarm_left_joint1+openarm_left_joint2,openarm_left_joint4,openarm_left_finger_joint1,openarm_left_finger_joint2"
```

The first field is the shoulder and may name two joints joined by `+`, the
forward and back swing then the sideways one. A leading `-` on any joint name
says that joint runs against the model's sense. That is not a detail you can
skip on a humanoid: OpenArm's left shoulder has URDF axis `0 1 0` and travel
-200 to 80 while the right has `0 -1 0` and -80 to 200, so the same commanded
angle swings one arm forward and the other backward.

## What runs between your body and the motors

```
webcam -> MediaPipe -> landmarks
                          |
        depth: MediaPipe's estimate, or limb-length trigonometry
               (lengths.py, using the calibrated lens if there is one)
                          |
        torso frame, then shoulder and elbow angles          (pose.py)
                          |
              One Euro filter, pitch unwrapping              (filters.py)
                          |
               joint limits, per-joint switches              (mapping.py)
                          |
                    joint speed ceiling                      (filters.py)
                          |
                       ArmCommand                            (command.py)
                          |
              mock | ROS 2 /joint_states | LeRobot           (backends/)
```

Angles are measured in a frame built from your own torso, up along the spine
and across the shoulders, so leaning or turning does not move the robot. That
frame is only as good as the four points defining it, so it is refused outright
when a shoulder or a hip is below the confidence threshold. Skipping that check
was a real bug: the arm landmarks were validated and then measured in a frame
built from hips nobody had looked at, and on one recorded session those hips
were guesswork on 11 percent of frames. A bad hip does not corrupt one arm, it
tilts both.

Everything left of `ArmCommand` knows nothing about robots and everything right
of it knows nothing about bodies. That line is what lets the same tracking front
end drive a printed line in a terminal, a simulated OpenArm, or a follower on a
USB bus, without the perception code changing.

The filtering is not decoration. Landmarks jitter by a few pixels when you are
perfectly still, and that jitter becomes servo chatter. A One Euro filter
smooths hard when you are slow, where jitter is visible, and barely at all when
you are fast, where lag is visible. A rate limiter caps commanded joint speed
as the last guard between a tracking glitch and the hardware. Measured on a
jittering synthetic hand, the filter stack cuts joint chatter to under a
quarter of what the raw signal produces, and a still hand commands under 0.1
degrees per frame.

## How this was built

The method, if it can be called that, is that nothing counts as working until it
has been run, and that anything surprising gets measured rather than argued
about.

**Drive it, then read the numbers.** Almost every hard-won fix in this project
came from running the thing and looking at recorded joint angles, not from
reading the code. The mirrored preview inverting sideways motion, the arm
flinging round as it passed vertical, the far arm pinned against its limit for
89 percent of a session: none of those are visible in a diff. They are all
pinned by tests now, and the test names say what they protect.

**Find an invariant that does not need ground truth.** You rarely have a true
answer to check against, so the useful move is to find something that must be
true and test that instead. A limb cannot change length, so limb-length
constancy tests a depth estimate without any reference data, and it is what
settled whether MediaPipe's depth channel was worth using. A limb cannot appear
longer than it is, so the excess is the scale error, which is how the running
session works out what `torso_m` should be. A body cannot have two
different-length arms, so left against right says whether the operator was
standing square. Each of those replaced an argument with a measurement.

**Test the right invariant.** The first version of the squareness check compared
each arm segment separately and failed a body that was perfectly square, because
MediaPipe slides the elbow along the arm. Shoulder to wrist was the constraint
that actually holds. Picking the wrong invariant is worse than picking none, as
it fails confidently.

**Refuse rather than report.** Several tools used to print a confident answer
from data that could not support one, which is how you get told your shoulders
are 13 cm across. They now stop instead: `measure_body.py` refuses a run with a
limb missing or an impossible shoulder ratio, `body_frame` returns nothing when
the hips are guesswork, and the calibration flags a solve whose views were all
at one angle.

**Never lose the operator's work.** An early version of the calibration tool
threw away 37 captured views on one press of Escape. It has no discard key at
all now; every exit path solves what it has. Similarly the T-pose tool measured
people while they were still walking back from the keyboard, so it grew a live
preview and a countdown long enough to actually get into position. If a tool
makes somebody stand in front of a camera, wasting that take is the expensive
failure.

**Keep the hardware out of the tests.** MediaPipe and OpenCV are imported inside
the functions that need them, and bodies and hands are built arithmetically in
`tests/synthetic.py`. So a test can place an arm at a known angle and demand the
measurement recovers it, and the whole suite runs in about a second with nothing
plugged in.

**Write down what was rejected, and why.** `STATUS.md` carries the things that
were built and deleted: an iPhone LiDAR source, a depth reconstruction that
trusted MediaPipe for magnitude, a lean-dependent hybrid, heavier filtering. The
notes are worth more than the code was, because the next person to have the same
idea gets the measurement instead of the enthusiasm.

## Safety

The arm is engaged only after several consecutive frames of solid tracking, so
a single-frame false positive cannot move it. Losing tracking holds the last
pose for a configured timeout, then parks the arm at a home pose once and stops,
because repeating a park command every frame would fight anyone physically
repositioning the arm. A fist clutches out. Joint limits are clamped and joint
speed is capped on every path, including the body path, where there is no IK and
no workspace and those clamps are the only thing between your range of motion
and the robot's.

The default timeout is 0.7 seconds. `configs/openarm.toml` raises it to 2.0,
because on that camera one elbow and wrist drop from 0.98 confidence to 0.06 in
bursts on 9 percent of frames, and the hips on 11 percent, and parking on each
of those made the arm freeze, snap to hanging, and then pause while it re-earned
engagement. Holding through a sub-second dropout is smoother and safer than
commanding a move nobody asked for. Lower it again on real hardware, where
parking is what stops an arm being left mid-reach with nobody watching it.

Start with `--backend mock`, move to `--backend ros2` and watch it in RViz, and
only then attach hardware.

## Layout

```
src/vision_teleop/
  app.py          camera loop, window, orderly shutdown
  cli.py          every flag, TOML profile loading
  config.py       all tunable values, landmark topology, palette
  geometry.py     pure maths, no third-party imports
  filters.py      EMA, One Euro, rate limiter, Schmitt trigger
  hand.py         landmarks to palm, pinch, curl
  pose.py         landmarks to shoulder and elbow angles, torso frame
  lengths.py      camera intrinsics, depth rebuilt from measured limb lengths
  kinematics.py   two-link forward and inverse kinematics
  mapping.py      HandMapper and PoseMapper, both producing ArmCommand
  command.py      ArmCommand, the perception to hardware contract
  session.py      engagement state machine, watchdog, throttle, recorder
  overlay.py      the operator's view
  tracker.py      model download and MediaPipe wrappers
  backends/       mock, ROS 2, LeRobot
configs/          session profiles
scripts/rviz.sh   one command: robot state publisher, RViz, teleop
tools/
  dry_run.py           whole pipeline from a scripted hand, no camera or robot
  calibrate_camera.py  chessboard calibration, writes camera.json
  measure_body.py      T-pose measurement for the limb-length depth mode
tests/            252 tests, none of which need a camera
```

## Testing

```sh
pytest -q
python3 tools/dry_run.py
```

The suite runs with no camera, no model download and no robot, because the
control path is separated from the hardware and MediaPipe is only imported
inside the functions that need it. Bodies and hands are built arithmetically in
`tests/synthetic.py`, so a test can place an arm at a known angle and demand
that the measurement recovers it. The camera calibration is tested by projecting
a synthetic body through a known pinhole camera and checking the reconstruction
gets the angles back.

`tools/dry_run.py` drives the whole pipeline from a scripted hand and asserts
the safety invariants, so a regression that slips past the unit tests still
fails CI.

Several tests are there to pin bugs that were found by running the thing rather
than by reading the code, and their names say what they protect:

- `test_a_mirrored_preview_does_not_reverse_sideways_motion`. Flipping the
  frame does two things at once, reflecting the image and making MediaPipe
  relabel the arms. Correcting only the labels leaves sideways motion inverted
  while forward and back stay correct.
- `test_the_chest_faces_the_camera`. MediaPipe's z grows away from the lens, so
  a chest facing it points along negative z. Backwards here inverts every
  forward and back command.
- `test_an_arm_raised_overhead_does_not_jump_a_full_turn`. `atan2` returns
  angles in (-pi, pi], so an arm a couple of degrees past vertical flips from
  +178 to -178, a 356 degree command for a 4 degree movement.
- `test_a_mirrored_arm_gets_the_opposite_joint_sign`. The two shoulders of a
  humanoid turn about opposite axes.
- `test_a_turned_operator_keeps_the_scale`. The failure that pinned one arm
  against its limit for most of a session.
- `test_a_frame_built_on_invented_hips_is_refused`. The torso frame is what
  every angle is measured in, so a hip the tracker guessed at tilts both arms.
- `test_a_calibrated_run_does_not_care_what_standoff_was_configured`. With the
  lens measured, distance is solved per frame rather than promised in a config.

## Known limitations

- `joint3`, the upper arm's axial rotation, is pinned at zero. Doing it
  properly means the SEW swivel angle, rotating the elbow about the line from
  shoulder to wrist, which would make the elbow position match rather than just
  the hand direction.
- No gripper on the body path. The jaws are parked open. The hand path has a
  working pinch-driven gripper.
- The LeRobot backend has never driven a physical arm.
- `--depth lengths` is sensitive near the image plane, as described above, and
  the shipped `torso_m` is deliberately 19 percent larger than the geometrically
  correct value because it drives better that way.
- The measurements in `configs/openarm.toml` are specific to one operator and
  one camera. Run both calibrations for yourself.
- Tracking quality is not symmetric, and that is usually the room rather than
  the code. On the session this was tuned against, one arm's elbow and wrist
  fell to 0.06 confidence on 9 percent of frames while the other never went
  below 0.82, which was dark sleeves against a dark curtain on one side and a
  plain wall on the other. Even lighting and a contrasting top do more than any
  threshold.
- One person is tracked. A second body in frame is a bystander, and a bystander
  must not be able to take the robot.

## Further reading

- Casiez, Roussel and Vogel, "1 Euro Filter", CHI 2012, which the smoothing
  comes from.
- Wu et al. 2005, the ISB shoulder convention, of which the pitch and roll pair
  in `pose.py` is a two-angle reduction.
- Zhang, "A Flexible New Technique for Camera Calibration", 2000, which is what
  `cv2.calibrateCamera` implements.
- [MediaPipe Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker)
  for the 33-point topology.
- [OpenArm](https://github.com/enactic/openarm) for the robot this is developed
  against.
- `STATUS.md` for where the project actually stands, including what was tried
  and thrown away.

## License

MIT. See `LICENSE`.
