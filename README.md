# uvms-simlab

ROS 2 controllers, planning, RViz interaction, teleoperation and experiment tools
for [uvms-simulator](https://github.com/edxmorgan/uvms-simulator).
Exported ROS package: `simlab`.

## Use SimLab

Install and build both packages using the shared
[installation guide](https://github.com/edxmorgan/uvms-simulator/blob/main/doc/installation.rst).
Follow [First Simulation](https://github.com/edxmorgan/uvms-simulator/blob/main/doc/userdoc.rst)
for launch and operation.

- [Controls, waypoints and obstacles](https://github.com/edxmorgan/uvms-simulator/blob/main/doc/controls_and_menus.rst)
- [Replay, recording and disturbance injection](https://github.com/edxmorgan/uvms-simulator/blob/main/doc/replay_and_experiments.rst)
- [ROS API](https://github.com/edxmorgan/uvms-simulator/blob/main/doc/services_and_interfaces.rst)
- [Batch RL training](https://github.com/edxmorgan/uvms-simulator/blob/main/doc/rl_training.rst)

## Extend SimLab

The [developer guide](https://github.com/edxmorgan/uvms-simulator/blob/main/doc/developer_guide.rst)
covers controller, planner, trajectory, IK, obstacle and waveform plugins, model
exports and testing.

- `simlab/controllers/`: feedback and replay controllers.
- `simlab/motion_planning/`: planners, trajectories, replanning and kinematics.
- `simlab/disturbances/`: disturbance waveforms.
- `simlab/dynamic_obstacle_sources/`: obstacle behavior sources.
- `resource/`: model exports, profiles and assets.
- `uvms_rl/`: batch environments, tasks and training.

Vehicle Ruckig trajectories are calculated locally. Collinear planner samples
are merged; genuine corners retain zero-velocity, zero-acceleration transitions.
This avoids the Community version's cloud waypoint API and retains the planned
corners, at the cost of stopping at bends rather than blending through them.

Joint-space vehicle and whole-body planning share the planned travel-heading
policy and angular limits. The default `vehicle_path_yaw_mode=path_heading`
compiles turns, translation and final attitude before validation and execution.
One control-loop execution owner samples both kinds of trajectories; controllers
and observers share an immutable issued-reference snapshot. Per-robot moving
reference markers use complete latest-only MarkerArray snapshots, separately
from durable path geometry. See the developer guide for clock, admission and
transport contracts and their validation limits.

## Disturbance feedback

`robot.get_state()` includes `vehicle_disturbance` and `arm_disturbance` alongside
motion feedback. Each snapshot contains `mean`, full `covariance`, `valid`,
`components`, `stamp_ns` (the ROS feedback timestamp), `posterior_stamp_ns`,
`process_covariance_rate`, reset `generation`, `frame`, `observable`, and per-joint
`component_status` (vehicle: `None`). The sole telemetry decoder and component
selection rules live in `simlab/disturbance_feedback.py`; robot state, task-wrench
inference, the live plot and RViz effort visualization all consume that contract.
There is no fallback from missing full covariance to separate variance fields.
Vehicle order is force XYZ then moment XYZ, in the same body axes as `body_vel`
(N and N·m). Arm order is joint torques e, d, c, b (N·m), excluding the grasper.
Arm `observable` masks unavailable, locked or limit-constrained directions;
vehicle `observable` is `None` because no per-axis observability flag is exported.

Before the first feedback message the snapshots are `None`. Missing or malformed
estimates/covariances are `None` with `valid=False`; missing data never become zero
load or retain a previous estimate. Validity describes the received sample:
consumers must also check normal feedback freshness and the sample timestamp.
Returned values are immutable tuples in independent snapshot dictionaries.
Covariance is posterior uncertainty, not a certified disturbance bound.
The posterior epoch is updated only when that posterior advances. Publishing
another message during a pause does not re-date the estimate. Process covariance
is the full continuous density used by the source EKF, including correlations;
SimLab supplies no duplicate noise defaults. Missing metadata stays unavailable.

The optional Namor family exposes six unified controller selections:

| Selection | Disturbance input and solver |
|---|---|
| `OursQPOASES` | None; qpOASES |
| `OursMeanQPOASES` | EKF mean, zero uncertainty margin; qpOASES |
| `OursAwareQPOASES` | EKF mean and age-predicted uncertainty margins; qpOASES |
| `OursIPOPT` | None; IPOPT |
| `OursMeanIPOPT` | EKF mean, zero uncertainty margin; IPOPT |
| `OursAwareIPOPT` | EKF mean and age-predicted uncertainty margins; IPOPT |

Each selection calls Namor once with the complete vehicle/arm state and
reference pair. A single QP enforces both vehicle and joint Lyapunov decrease
conditions. The controller model and effort metric are block diagonal; a single
condition on the summed Lyapunov function would define a different control law
and is not selected by these adapters.

Solver selection belongs to each controller instance and is recorded as
`solver_backend` in its configuration. The IPOPT variants share the qpOASES
variants' gains, models, limits, and disturbance treatment. Their arm-hold and
unified command functions use the selected backend without automatic solver
fallback. Runtime tuning and saved profiles remain independent, so match gains
before comparing runs.

All available controllers prepare their models and solver functions at startup,
before the control executor runs. Selection binds an already prepared instance;
no model or solver is constructed during a controller switch or control tick.
Preparation and activation times are logged separately, with previous and new
controller names for each switch. Every controller receives one feedback packet
with motion states and disturbance estimates. Reset and resume share the normal
state callback: after release, a newly advanced state frame must arrive before
output is enabled. The existing 0.5-second freshness budget is unchanged.

The Aware variants declare arm/vehicle disturbance-risk settings in the tuner.
Their uncertainty margins are experimental: calibration is unproven and the
correction can be discontinuous near zero tracking error. Selection does not
establish a probabilistic robustness guarantee. Namor owns prediction and the
control law; SimLab passes the normal feedback snapshot without another observer.

The two estimated-disturbance modes reject invalid/incomplete estimates.
An unobservable arm estimate (locks, joint stops, or the hardware shadow
observer) temporarily disables arm disturbance compensation. Compensation resumes
when all arm directions are observable; vehicle compensation remains independent. No unobservable load is supplied as a
measured zero. Namor predicts uncertainty using posterior age; mean-only
compensation consumes the estimated mean without that prediction.
For free-joint benchmarks, `arm_joint_locks:=false` disables artificial locks;
use the same plant settings for all modes. Joint limits remain active.
Relaunch after installing the updated native interfaces; an already-running process retains its old exports.

After building/installing both packages, verify the installed plugin and URDF
together with `ROS_DOMAIN_ID=77 python3 test/check_installed_disturbance_launch.py`.
This uses only simulated hardware in a separate ROS domain. It checks hardware
activation, full disturbance snapshots, posterior/control clock agreement, and
that pausing physics leaves posterior epochs unchanged while publishing continues.
`ROS_DOMAIN_ID=78 python3 test/check_controller_handoff.py` additionally tests an
installed headless interactive launch with joint locks enabled by default,
mode switches during execution, task-space target changes, and
paused-reset resume with both disturbance-based modes. It uses simulated hardware.

## Controller configuration

Tuning defaults live in `resource/controller_profiles/defaults.yaml`. Each controller
owns its `tuning_fields` declaration; startup profiles and live edits use the same
validator. This applies to PID, InvDyn, SMC and the NAMOR adapters.
A saved profile can be loaded with the ROS parameter
`<robot_prefix><registry_name_lowercase>_profile` (for example,
`robot_real_pid_profile` or `robot_real_oursqpoases_profile`). The optional controller
uses the separately installed Namor dependency. Vehicle controllers that use a
disturbance mean or uncertainty require the active disturbance EKF. SimLab
reports an incompatible selection before it replaces the running controller.

The six NAMOR simulation controllers use arm-only normalized weights by default;
no additional profile is required. Vehicle weights and hardware-profile tuning
are unchanged. See [arm weight defaults](resource/controller_profiles/arm_only_normalization.md).

`controller_profiles.py` handles YAML, `controller_configuration.py` handles the
backend request, and `controller_tuning.py` renders the declared fields. Command
serialization belongs to `controller_msg.py`; recorded context and performance
telemetry belong to `controller_trace.py`. Neither adds controller equations.
Profiles are loaded at startup or on explicit request, never in the control loop.

## Arm geometry ownership

Floating-KinDyn's `usage/alpha_reach.py::Params` owns the workspace model
configuration. Its forward-kinematics notebook exports `workspace.npy` with
`workspace.json`; install both under `resource/model_functions/arm/` together.
The JSON supplies the mount, tool transform and sampled joint bounds. SimLab
loads it once for controller model packing, FK/IK and workspace screening;
controller profiles cannot override geometry. The point-cloud hash detects
mixed exports. Changing the source geometry requires regenerating the pair.

Live actuator limits remain authoritative in `robot_description`. Startup
checks that they fit within the exported sampling bounds; a wider actuator
range requires regenerating the workspace rather than silently using an
undersized hull. Controller gains remain in `controller_profiles/defaults.yaml`.

Arm position IK accepts a complete request: target XYZ, measured joints,
actuator bounds and tool transform. It uses the exported FK and its exact
Jacobian, with bounded retries when the measured-posture solve fails. Results
and diagnostics belong to each request; the unbounded analytic runtime path
and its artifact have been removed.

Runtime scene changes stage candidate collision geometry privately and check
all robot base positions with the navigation sphere before commit. A conflict
keeps the old scene under the existing scene hold; reselect the current scene
to release that hold before moving to a pose clear of the desired environment.
Positions are rechecked at commit in case feedback moved during preparation.

## Constrained task reorientation

The user target is authoritative. With `WholeBodyRRTConnect` selected, a planning
request settles the robot, captures its measured start, then plans to the
captured target position and orientation.
Planning never relocates the target to feedback. Target edits during preparation
invalidate old results through the backend's target generation.

A target position tolerance specifies endpoint acceptance. A hard tool-position
region along the entire trajectory is a separate, explicit request constraint;
it is never inferred to change the selected planner. An orientation edit during
unfinished travel replans to the user target rather than relocating the marker.

The selected task planner governs every request, including translation,
rotation and combined target edits. Endpoint IK solves and admits an endpoint;
it never switches automatically to a trajectory planner. Select
`WholeBodyRRTConnect` explicitly for continuous whole-body planning. Whole-body
execution consumes only that saved selection and does not accept a per-request
configuration override. Explicit solver position constraints retain their
strict start-in-region contract. Whole-body execution currently requires fully
simulated vehicle and manipulator components. Target generations are captured atomically, checked
during settling, and locked against edits when a complete reference is admitted.

Floating-KinDyn owns the exact tool-pose lift and its path derivatives. Export
`endpoint_ik_ipopt.casadi` and `task_curve.casadi` together; the source export CLI
and IK notebook generate both. Startup rejects a task curve whose embedded FK
differs from the installed forward model. The launched planning engine owns the
numerical solvers; the control client owns no duplicate whole-body solver.

The planner returns an immutable source curve, not a joint/vehicle waypoint
approximation. Timing uses conservative derivative bounds; collision and nominal
actuator admission evaluate the issued curve. One sampler factory serves planning
previews and execution, and the existing control-loop clock advances both vehicle
and arm. Reconstructed RRT edges retain their exact selected curves.

Constrained connections can interpolate either tool orientation or vehicle
orientation while preserving the same tool-position region and endpoint poses.
The selected mode travels with each immutable source segment. Necessary cost
and timing bounds order the local connection family; full geometry, conservative
timing and sampled nominal actuator checks admit the selected curve. One preferred
direct connection is attempted before native graph search. A failed route or
timing attempt does not discard its endpoint: each directed graph edge retains
the exact admitted curve and timing, and other routes can reach the same goal.
`WholeBodyRRTConnect` uses native RRTConnect with this connection oracle. It
returns a first executable path under the request budget; it does not promise
globally minimal executable cost.
Geometry, reference and full-derivative guide evaluators are expanded and cached during launch asset
preparation. The canonical export still owns model identity and equations;
planning and control reuse those prepared evaluators. Each collision request
captures fixed mesh bounds and stationary obstacle boxes once for its detached
scene snapshot. One shared collision asset compiler supplies meshes and bounds;
requests construct their mutable query objects once. A conservatively enclosing
native sphere can prove clearance cheaply; overlap falls back to the original
mesh query. The sphere is not a replacement collision model.

Motion validation bounds every collision link's sweep over the actual curve.
Source joint-origin reaches and path derivative bounds, captured rigid attachments,
and mesh radii establish interval clearance for the environment and self pairs.
Unresolved intervals subdivide under the same deadline. Clear sampled states alone
do not admit an edge. Reference batches use the same evaluator and time grid as
scalar execution samples; no new reference clock or tracking guard is introduced.

Joint and task planning share finite travel-facing preferences and accumulated
motion cost. `heading_preference_weight` in `planning_profiles/whole_body.yaml`
controls that preference; terminal axis alignment remains a separate constraint.
Short corrections can keep heading instead of making departure and arrival turns.
Search and timing stay within the request budget; an unverified or late result
retains the previous reference.

## MCAP to replay profiles

`mcap_to_replay_profile` converts a rosbag2 directory into `commands.csv` and
`replay.json` for one robot. Select one continuous trial when a recording
contains resets. Window offsets use bag receive time; `--end-time` is exclusive.
For example, from the workspace root:

```bash
ros2 run simlab mcap_to_replay_profile \
  recordings/<session>/mcap my_trial --robot-prefix robot_1_ \
  --start-time 4 --end-time 14 \
  --vehicle-mode track_reference --manipulator-mode track_reference \
  --feedback-controller InvDyn
```

The default modes are `replay_command` for both components, which replay
recorded vehicle wrench and arm effort. `track_reference` instead supplies
recorded poses, velocities and accelerations to the selected feedback controller;
both components can choose their modes independently. Reference-only conversion
preserves every reference sample. Mixed conversion aligns references causally to
state samples and rejects missing or stale references. Identical reference
retransmissions are deduplicated; conflicting duplicates, backwards clocks,
missing required interfaces and unusable timing are rejected.

The default output is the source `resource/playback_profile` directory when
available. CmdReplay reads installed profiles: rebuild/install SimLab after
generating a source profile, or supply
`--output-root "$(ros2 pkg prefix simlab)/share/simlab/playback_profile"` to write
directly to its installed profile directory. Restart the interactive controller
after adding a profile so its menu includes the new entry. `--force` replaces generated files only after the new profile is
prepared and preserves other files in the profile directory.

The manifest records the source bag, selected window and extraction settings.
Select a matching `--dynamics-profile` (default `dory_alpha`); conversion does not
infer plant parameters, restore joint locks, or reproduce disturbance injection
and estimator settings. Keep the original MCAP for metrics and experimental
provenance; a replay profile contains inputs and initial state rather than the
complete recording.

The position-region construction constrains the nominal planned path. Measured
tracking error is handled by the controller and does not stop execution when the
tool leaves that nominal region. Scene freshness and collision-geometry changes
remain execution validity checks.

## License

[AGPL-3.0-or-later](LICENSE). Imported assets retain their bundled licenses.
