OGES controller adapters
========================

``controllers/oges_common.py`` supplies shared dynamics, frame conversion,
configuration and disturbance-estimate handling. The six unified selections in
``controllers/oges_combined.py`` call Namor with the complete vehicle/arm state
and reference pair. Their QP enforces the vehicle and four-joint CLF conditions;
the grasper uses bounded PD outside those conditions.

The adapter contains no load adaptation, observer-tracking learning,
post-control filter, custom projection metric or separate diagnostics publisher.
Weights, effort limits and shared nominal-model selection remain explicit.
The controller algorithms live in Namor; this adapter does not reimplement them.

Controller ownership
--------------------

* OGES law: Namor (``controls/clf_udwadia_koganti.py``,
  ``controls/geometric.py``).
* Vehicle PID, inverse dynamics and SMC: diff_uv (``diffUV/controller.py``),
  loaded by SimLab as exported CasADi functions.
* Arm PID, inverse dynamics and SMC, including grasper effort:
  Floating-KinDyn-Graph (``system/controllers.py``), likewise exported.
* SimLab: ROS inputs, coordinate conversion, nominal-model data, controller
  configuration, controller-state storage and API calls. Controller defaults
  come from ``resource/controller_profiles/*.yaml`` through
  ``controller_profiles.py``.

Combined vehicle/joint control
------------------------------

``OursQPOASES`` and ``OursMeanQPOASES`` use Namor's
``uvms_policy(decrease='separate', include_grasper=True)``. One call receives
the vehicle and all arm references from the same issued-reference snapshot.
The grasper uses the same bounded PD law in Namor and is outside the combined
Lyapunov conditions. Both original conditions are enforced by the same QP;
they are not replaced by a condition on their sum. The controller model stacks the existing vehicle/arm mass
matrices with zero interaction blocks; it does not introduce physical coupling.

``paired_control`` dispatches one whole-body call in planner, replay-settle,
and paired reference-replay operation. PID, inverse dynamics and SMC retain
their vehicle/arm command functions.
Combined replay feedback requires references for both vehicle and arm; mixing
feedback for one part with recorded commands for the other is rejected.
The dedicated arm-hold mode keeps the existing arm-only law.
The mean-compensated selection uses the existing EKF snapshot admission and
disables arm compensation while its disturbance estimate is unobservable.
``OursAwareQPOASES`` and ``OursAwareIPOPT`` use the existing Aware
prediction and risk settings. The two disturbance factors are stacked with
zero cross blocks; each original Lyapunov row keeps its own directional
margin. These margins depend on the supplied estimator and uncertainty
assumptions; this adapter does not calibrate probability bounds.

``OursQPOASES``, ``OursMeanQPOASES`` and ``OursAwareQPOASES`` use qpOASES.
Their corresponding ``IPOPT`` selections solve the same problems using only
IPOPT. Selection is local to each controller, including its arm-hold command function, and the
configuration snapshot records ``solver_backend``. Both variants use the same
default gains and bounds; neither switches to another solver on failure.
The Aware selections share the same vehicle and arm risk parameters across
solver backends.

All six simulation selections load arm-only normalized weights directly from
``resource/controller_profiles/defaults.yaml``. Position and velocity scales are
5 degrees and 10 degrees/s, respectively; position, velocity and cross-term
coefficients are scaled consistently, while ``ac`` remains unchanged. Vehicle
weights and decay settings retain their original values. Hardware-profile
weights are unchanged. No separate profile or regenerated model is required.

Controller preparation and switching
------------------------------------

All available controllers build their models and solver functions during robot
startup, before the control executor runs. The controller menu selects an
already prepared instance; it never compiles a controller in a control or
replay callback. Preparation times and controller switches are logged separately.
Switch logs identify the previous and selected controller and activation time.
The 0.5-second control-callback freshness limit is unchanged.

Reproducible solver comparison
------------------------------

After sourcing the ROS workspace, export the simulator source plant functions
and run the production adapters without a running ROS simulation::

   python3 /home/mr-robot/sci_ws/Floating-KinDyn-Graph/usage/export_planning_models.py /tmp/whole-body-control-models
   PYTHONPATH=$PWD:$PYTHONPATH OPENBLAS_NUM_THREADS=1 python3 tools/evaluate_combined_controller.py \
       --models /tmp/whole-body-control-models --output /path/to/new/results --seconds 20 --rate 150

The test compares ``OursQPOASES`` and ``OursIPOPT`` on point-to-point
stabilization and smooth trajectory tracking, with identical model, gains,
initial conditions, actuator limits, integration schedule, and references. It saves raw NPZ traces,
effective configurations, RMS vehicle/joint/tool errors, effort and runtime
metrics, and PDF/PNG plots. Both task and joint spaces are measured in each
task. RMS values include the initial transient.

The baseline starts at 4 m depth, below the source plant's 3 m surface-support
transition. Before each run, the controller's equilibrium effort must give
source-plant acceleration below ``1e-8``. A failed equilibrium check rejects the
run. Testing near the surface requires a declared model-mismatch condition;
the current Namor restoring export uses fully submerged buoyancy.

The headless plant uses the exported unlocked independent vehicle/arm equations
and a 30-newton thruster box after allocation. Allocation discrepancies are
recorded. The grasper is held at its constant reference. The test excludes motor
locks, EKF execution, external disturbance injection and physical interaction
dynamics; it compares solver backends, not hardware performance.
Recorded timing is warmed desktop wall time, not a real-time guarantee.
