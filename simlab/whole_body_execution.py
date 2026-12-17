"""Opt-in simulation admission through the existing backend and launch-owned planning server.

Configuration supplies explicit limits and a nominal model profile. Backend
captures measured state, the goal marker, auxiliary-link poses and collision
scene. The launch-owned planner prepares static assets; one control tick samples both
vehicle and arm. Joint-space planning retains its existing path; task endpoints share one IK owner.
"""
from collections import deque
from dataclasses import replace
from functools import lru_cache
import copy
import hashlib
import json
from time import monotonic
import xml.etree.ElementTree as ET

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from scipy.spatial.transform import Rotation
from tf2_ros import TransformException

from simlab.dynamics_profiles import load_robot_dynamics_profile, NominalModel
from simlab.motion_planning.whole_body import (WholeBodyPlanningRequest, WholeBodyReference,
    WholeBodyLimits, DEFAULT_MOTION_WEIGHTS, DEFAULT_HEADING_PREFERENCE_WEIGHT,
    finite_array, whole_body_defaults, validate_collision_mode)
from simlab.motion_planning.result import MotionPlanResult
from simlab.task_solver_diagnostics import TaskSolverDiagnostics, trajectory_summary
from simlab.motion_planning.kinematics.inverse.whole_body import aligned_target_rotation
from simlab.motion_planning.trajectory_generators.whole_body import trajectory_from_payload

AUXILIARY_POSITION_TOLERANCE_M = .001
# Reserve half the admission displacement for drift over the 1 s planning budget.
START_POSITION_TOLERANCE_M = .005
START_ANGLE_TOLERANCE_RAD = .01
START_JOINT_TOLERANCE_RAD = .005
PLANNING_BUDGET_SEC = 1.


class PlanningVelocityWindow:
    """Time-weighted vehicle feedback over the whole-body planning horizon."""

    def __init__(self):
        self._samples = deque()
        self._generation = None

    def add(self, stamp_ns, generation, velocity, pose):
        samples = self._samples
        if (generation != self._generation or (samples and (
                stamp_ns < samples[-1][0] or stamp_ns - samples[-1][0] > 200_000_000))):
            samples.clear()
        self._generation = generation
        velocity = np.asarray(velocity, dtype=float)
        pose = np.asarray(pose, dtype=float)
        if (velocity.shape != (6,) or pose.shape != (6,)
                or not np.isfinite(velocity).all() or not np.isfinite(pose).all()):
            samples.clear()
            return
        if samples and stamp_ns == samples[-1][0]:
            return
        samples.append((stamp_ns, velocity.copy(), pose.copy()))
        cutoff = stamp_ns - round(PLANNING_BUDGET_SEC * 1e9)
        while len(samples) > 1 and samples[1][0] <= cutoff:
            samples.popleft()

    def summary(self):
        samples = self._samples
        if len(samples) < 2:
            return None
        end = samples[-1][0]
        cutoff = end - round(PLANNING_BUDGET_SEC * 1e9)
        if samples[0][0] > cutoff:
            return None
        times = np.array([stamp - cutoff for stamp, _, _ in samples], dtype=float)
        velocities = np.array([velocity for _, velocity, _ in samples])
        poses = np.array([pose for _, _, pose in samples])
        velocities[0] += (-times[0] / (times[1] - times[0])) * (velocities[1] - velocities[0])
        times[0] = 0.
        mean_velocity = np.diff(times) @ (velocities[:-1] + velocities[1:]) / (2. * times[-1])
        # A signed average alone can hide motion that reverses direction.
        rotations = Rotation.from_euler('xyz', poses[:, 3:])
        position_drift = np.max(np.linalg.norm(poses[:, :3] - poses[-1, :3], axis=1))
        attitude_drift = np.max((rotations[-1].inv() * rotations).magnitude())
        return mean_velocity, (position_drift <= START_POSITION_TOLERANCE_M
                               and attitude_drift <= START_ANGLE_TOLERANCE_RAD)


def _with_settling_velocity(robot, state):
    window = getattr(robot, '_planning_velocity_window', None)
    summary = None if window is None else window.summary()
    if summary is None:
        return state
    average, pose_steady = summary
    return dict(state, settling_body_vel=average, settling_pose_steady=pose_steady)


def measured_start_is_settled(state):
    instant = np.asarray(state['body_vel'])
    velocity = np.asarray(state.get('settling_body_vel', instant))
    joints = np.asarray(state['dq'])
    if (instant.shape != (6,) or velocity.shape != (6,) or joints.shape != (4,)
            or not np.isfinite(np.r_[instant, velocity, joints]).all()):
        return False
    # Keep the vehicle-plan braking limits as an immediate veto for motion
    # that has just begun and has not propagated through the averaging window.
    return (state.get('settling_pose_steady', True)
            and np.linalg.norm(instant[:3]) <= .02 and np.linalg.norm(instant[3:]) <= .05
            and np.linalg.norm(velocity[:3]) <= START_POSITION_TOLERANCE_M/(2*PLANNING_BUDGET_SEC)
            and np.linalg.norm(velocity[3:]) <= START_ANGLE_TOLERANCE_RAD/(2*PLANNING_BUDGET_SEC)
            and np.max(np.abs(joints)) <= START_JOINT_TOLERANCE_RAD/(2*PLANNING_BUDGET_SEC))


def stationary_start(vehicle_pose, state):
    """Capture a rest reference with bounded measured initial tracking error.

    Estimated acceleration is feedback, not a commanded boundary derivative.
    In particular its noise must not prevent starting from a stationary hold.
    The planner still validates an exactly rest-to-rest nominal trajectory.
    """
    measured = WholeBodyReference(vehicle_pose, state['body_vel'], state['body_acc'],
                                 state['q'], state['dq'], state['ddq'])
    if not measured_start_is_settled(state):
        raise ValueError('Whole-body start is moving beyond the admission drift budget')
    return replace(measured, body_velocity=np.zeros(6), body_acceleration=np.zeros(6),
                   arm_velocity=np.zeros(len(measured.arm_position)),
                   arm_acceleration=np.zeros(len(measured.arm_position)))


def _tool_pose(robot, reference):
    from simlab.controller_profiles import arm_model_configuration
    from simlab.motion_planning.whole_body_model import task_reference_poses
    geometry = arm_model_configuration(robot._ik_resource_directory)
    return task_reference_poses(reference, robot.fk_eval,
        geometry['base_pose'], geometry['tip_offset'])[1]


def _admit_sampler(result, request, resource_directory):
    """Bind the returned evaluator to this request; physical admission is upstream."""
    if result.frame_id != request.frame_id or tuple(result.joint_names) != request.joint_names:
        raise ValueError('Whole-body curve frame/joint order differs from the captured request')
    if (result.metadata.get('model_revision') != request.model_revision
            or result.metadata.get('scene_revision') != request.scene_revision):
        raise ValueError('Whole-body result does not match the captured model/scene revision')
    sampler = trajectory_from_payload(result.trajectory_representation, resource_directory)
    first = sampler.sample(0.)
    if (not np.allclose(first.vehicle_pose[:3], request.start.vehicle_pose[:3], atol=1e-9, rtol=0)
            or abs(np.dot(first.vehicle_pose[3:], request.start.vehicle_pose[3:])) < 1.-1e-10
            or not np.allclose(first.arm_position, request.start.arm_position, atol=1e-9, rtol=0)):
        raise ValueError('Whole-body curve does not begin at the captured measured configuration')
    expected = request.tool_position_constraint
    actual = getattr(sampler, 'position_constraint', None)
    if expected is not None:
        if actual is None:
            raise ValueError('Whole-body curve omitted the hard tool-position constraint')
        if (set(actual) != {'center', 'radius'}
                or not np.array_equal(np.asarray(actual['center'], float), expected.center)
                or float(actual['radius']) != expected.radius):
            raise ValueError('Whole-body curve changed the hard tool-position constraint')
    elif actual is not None:
        raise ValueError('Whole-body curve introduced an unrequested tool-position constraint')
    return sampler


def default_configuration(backend, robot):
    """One installed planning profile; physical bounds retain their owners."""
    from simlab.controller_profiles import select_controller_defaults
    defaults = whole_body_defaults(get_package_share_directory('simlab'), joint_velocity=robot.ik_joint_velocity)
    arm, _ = select_controller_defaults(robot.prefix)
    velocity = np.asarray(defaults['velocity_limits'], float)
    if velocity.shape != (6+len(robot.arm.joints),):
        raise ValueError('Whole-body profile does not match the robot joint count')
    return _prepare_configuration(robot, dict(planner=defaults.get('planner', 'WholeBodyRRTConnect'), motion_weights=defaults['motion_weights'],
        collision_validation=defaults.get('collision_validation', 'swept'),
        heading_preference_weight=defaults['heading_preference_weight'],
        model_profile=getattr(robot,'active_model_profile',None) or defaults['model_profile'],
        limits=dict(position_bounds=np.vstack((
            np.asarray(backend.fcl_world.env_xyz_bounds, float).reshape(3, 2),
            np.column_stack((robot.ik_joint_lower, robot.ik_joint_upper)))).tolist(),
            velocity_limits=velocity.tolist(), acceleration_limits=defaults['acceleration_limits'],
            jerk_limits=defaults['jerk_limits'],
            max_vehicle_tilt=defaults['max_vehicle_tilt'],
            vehicle_tilt_tracking_margin=defaults['vehicle_tilt_tracking_margin'],
            actuator_names=[f'{robot.prefix}thruster_{i}' for i in range(1, 9)]+list(robot.arm.joints),
            effort_bounds=np.vstack((np.tile(defaults['thruster_effort_bounds'], (8, 1)),
                np.column_stack((arm.u_min, arm.u_max)))).tolist())))


def configure(backend, robot, text):
    if text == 'endpoint':
        if getattr(robot, '_whole_body_motion', None) is not None:
            robot.stop_execution()
        robot._whole_body_configuration = None
        return True, 'Task planning uses endpoint IK'
    if set(robot.execution_gate.simulated_components) != {'vehicle', 'manipulator'}:
        raise ValueError('Whole-body execution is currently available for all-simulation robots only')
    if getattr(robot, '_whole_body_motion', None) is not None or robot._motion_calculation is not None:
        raise ValueError('Stop the current whole-body request before changing its configuration')
    from simlab.motion_planning.planners.whole_body import WHOLE_BODY_PLANNERS
    if text in WHOLE_BODY_PLANNERS:
        config = default_configuration(backend, robot)
        config['planner'] = text
    else:
        config = _prepare_configuration(robot, json.loads(text))
    robot._whole_body_configuration = config
    return True, f"Task planning uses {config['planner']}"


def _prepare_configuration(robot, config):
    """Resolve and validate every task-trajectory configuration at its boundary.

    Selected whole-body requests consume a complete model object; a profile
    name is never a request model.
    """
    if not isinstance(config, dict):
        raise ValueError('Whole-body configuration must be a JSON object')
    from simlab.motion_planning.planners.whole_body import WHOLE_BODY_PLANNERS
    config = dict(config)
    if (set(config)-{'motion_weights', 'heading_preference_weight', 'collision_validation'} != {'planner', 'model_profile', 'limits'}
            or config['planner'] not in WHOLE_BODY_PLANNERS):
        raise ValueError('Expected a registered whole-body planner, model_profile and explicit limits')
    limits = WholeBodyLimits(**config['limits']).validate(len(robot.arm.joints))
    weights = finite_array(config.get('motion_weights', DEFAULT_MOTION_WEIGHTS), (4,), 'motion_weights')
    if np.any(weights <= 0):
        raise ValueError('motion_weights must be positive')
    config['motion_weights'] = weights.tolist()
    preference = float(config.get('heading_preference_weight', DEFAULT_HEADING_PREFERENCE_WEIGHT))
    if not np.isfinite(preference) or preference < 0:
        raise ValueError('heading_preference_weight must be finite and nonnegative')
    config['heading_preference_weight'] = preference
    config['collision_validation'] = validate_collision_mode(config.get('collision_validation', 'swept'))
    if (np.any(limits.position_bounds[3:, 0] < robot.ik_joint_lower)
            or np.any(limits.position_bounds[3:, 1] > robot.ik_joint_upper)
            or np.any(limits.velocity_limits[6:] > robot.ik_joint_velocity)):
        raise ValueError('Whole-body limits exceed the live arm limits')
    profile = config['model_profile']
    if not isinstance(profile, dict):
        profile = load_robot_dynamics_profile(profile)
    nominal=NominalModel.from_profile(profile)
    if getattr(robot,'model_registry',None) is not None and nominal.sha256!=robot.active_model_sha256:
        raise ValueError('Planner model must match the active shared model; import/apply the model before planning')
    config['model_profile'] = profile
    return config


@lru_cache(maxsize=2)
def _description_revision(description):
    return hashlib.sha256(description.encode()).hexdigest()


def scene_revision(backend):
    return _description_revision(backend.urdf_string)


def ready(backend, robot):
    return robot.planning_client.ready('whole_body')


def static_obstacles(backend, robot, *, snapshot=True):
    dynamic = backend.dynamic_world.snapshot() if snapshot else backend.dynamic_world
    error = dynamic.availability_error(exclude_owner=robot.prefix)
    if error:
        raise ValueError(error)
    records = []
    for obstacle in dynamic.obstacles.values():
        if obstacle.owner_robot == robot.prefix:
            continue
        if (not obstacle.velocity_valid or np.any(np.abs(obstacle.linear_velocity_world) > 1e-9)
                or np.any(np.abs(obstacle.angular_velocity_world) > 1e-9)):
            raise ValueError('Whole-body geometric planning currently requires stationary obstacles')
        records.append(dict(name=obstacle.obstacle_id, kind=obstacle.collision_type,
            dimensions=obstacle.collision_dimensions, resource=obstacle.collision_mesh_resource,
            scale=obstacle.collision_mesh_scale, xyz=obstacle.center_world.tolist(),
            rotation=obstacle.obstacle_to_world_rotation.tolist()))
    return sorted(records, key=lambda item: item['name'])


def _capture_execution_guard(backend, robot, request, obstacles,
                             auxiliary, auxiliary_frames, auxiliary_transform):
    """Capture comparisons once; retain immediate freshness and geometry checks."""
    captured_config = copy.deepcopy(robot._whole_body_configuration)

    def guard():
        if (backend.scene_transition or scene_revision(backend) != request.scene_revision
                or robot._whole_body_configuration != captured_config
                or static_obstacles(backend, robot, snapshot=False) != obstacles):
            raise ValueError('Whole-body planning scene or configuration changed')
        for name, (parent, child, swept) in auxiliary_frames.items():
            current = auxiliary_transform(parent, child, include_rotation=not swept)
            original = auxiliary[name]
            if (not np.isfinite(current[:3, 3]).all()
                    or np.linalg.norm(current[:3, 3]-original[:3, 3]) > .001):
                raise ValueError(f'Auxiliary collision joint moved during whole-body planning/execution: {name}')
            if not swept:
                angle = Rotation.from_matrix(original[:3, :3].T@current[:3, :3]).magnitude()
                if angle > .01:
                    raise ValueError(f'Auxiliary collision joint moved during whole-body planning/execution: {name}')
    return guard


def _target_is_current(backend, robot, revision):
    check = getattr(backend, 'task_target_is_current', None)
    return not callable(check) or check(robot, revision)


def _selected_configuration(robot):
    """Execution consumes planner selection; requests cannot override it."""
    config = getattr(robot, '_whole_body_configuration', None)
    if config is None:
        raise ValueError('Whole-body planning requires an explicitly selected whole-body task planner')
    if set(getattr(robot.execution_gate, 'simulated_components', ())) != {'vehicle', 'manipulator'}:
        raise ValueError('Whole-body execution is currently available for all-simulation robots only')
    return config


def plan(backend, robot, *, tool_position_constraint=None):
    """Execute the selected planner, settling before a rest-to-rest capture."""
    selected_configuration = _selected_configuration(robot)
    gate = robot.execution_gate
    if not gate.ready() or backend.scene_transition:
        return False
    if not ready(backend, robot):
        raise ValueError('Planning server unavailable; no motion requested')
    if getattr(robot, '_motion_calculation', None) is not None:
        return False
    capture = getattr(backend, 'capture_task_target', None)
    if callable(capture):
        target, target_revision = capture(robot)
    else:
        # Lightweight test/backends without target revisions keep their existing API.
        target = copy.deepcopy(backend.get_robot_targets(robot)[2])
        revision_getter = getattr(backend, 'task_target_revision', None)
        target_revision = revision_getter(robot) if callable(revision_getter) else None
    # Pausing freezes the plant state, including momentum. A rest boundary is
    # valid only when measured velocity is already small; otherwise the explicit
    # new request must release into feedback braking and settle before capture.
    if gate.startup_paused and not gate.authorized and measured_start_is_settled(_with_settling_velocity(robot, robot.get_state())):
        return _plan_from_settled_state(backend, robot, target,
                                        position_constraint=tool_position_constraint,
                                        target_revision=target_revision)
    revision = scene_revision(backend)
    robot._cancel_planning_settle()
    robot._navigation_epoch = getattr(robot, '_navigation_epoch', 0)+1
    robot._accept_planner_results = False
    robot.planner_action_client.cancel_active_goal()
    robot.vehicle_cart_traj.active = False
    # A new request replaces the prior motion with a settled measured start.
    # The captured user target remains the goal, including after interruption.
    robot.hold_pose_with_feedback(preserve_attitude=True)
    if not robot.authorize_motion(reset_controller=False):
        return False

    def submit():
        try:
            return _plan_from_settled_state(backend, robot, target,
                                            position_constraint=tool_position_constraint,
                                            target_revision=target_revision)
        except (ValueError, RuntimeError) as error:
            robot.node.get_logger().warning(f'Whole-body planning rejected; feedback hold retained: {error}')
            return False

    return robot._wait_for_feedback_settle(submit,
        lambda: gate.allows_output() and measured_start_is_settled(_with_settling_velocity(robot, robot.get_state())),
        lambda: (robot._whole_body_configuration is selected_configuration and not backend.scene_transition
                 and scene_revision(backend) == revision and ready(backend, robot)
                 and _target_is_current(backend, robot, target_revision)))


def _plan_from_settled_state(backend, robot, target, *, position_constraint=None,
                             target_revision=None):
    config = _selected_configuration(robot)
    started = monotonic()
    if not robot.execution_gate.ready() or backend.scene_transition:
        return False
    if not ready(backend, robot):
        raise ValueError('Planning server unavailable; no motion requested')
    state = robot.get_state()
    pose = robot._pose_from_state_in_frame(robot.world_frame)
    if pose is None:
        raise ValueError('Measured world pose unavailable')
    xyz, quaternion = robot._pose_to_xyz_quat_wxyz(pose)
    settling_state = _with_settling_velocity(robot, state)
    start = stationary_start(np.r_[xyz, quaternion], settling_state)
    if not _target_is_current(backend, robot, target_revision):
        raise ValueError('Task target changed before the planning start was captured')
    goal_xyz, goal_quaternion = robot._pose_to_xyz_quat_wxyz(target)
    marker_rotation = Rotation.from_quat(goal_quaternion[[1, 2, 3, 0]]).as_matrix()
    goal_rotation = aligned_target_rotation(marker_rotation, robot.ik_tool_axis)
    heading = goal_rotation[:, 2].copy() if robot.ik_align_vehicle_heading else None
    goal = np.r_[goal_xyz, Rotation.from_matrix(goal_rotation).as_quat()[[3, 0, 1, 2]]]
    trace = TaskSolverDiagnostics(robot, config['planner'])
    trace.emit('input', frame=robot.world_frame, controller=getattr(robot, 'controller_name', None),
        state_stamp_ns=robot._state_stamp_ns, start=start.as_payload(),
        measured_body_velocity_frd=state.get('body_vel'), measured_arm_velocity_edcb=state.get('dq'),
        settling_body_velocity_frd=settling_state.get('settling_body_vel'),
        measured_body_acceleration_frd=state.get('body_acc'), measured_arm_acceleration_edcb=state.get('ddq'),
        pose_layout='world XYZ + quaternion WXYZ; arm joints e/d/c/b radians; body FRD derivatives',
        marker_pose_world_xyz_quat_wxyz=np.r_[goal_xyz, goal_quaternion],
        effective_tool_pose_world_xyz_quat_wxyz=goal,
        selected_marker_axis=robot.ik_tool_axis, align_vehicle_heading=robot.ik_align_vehicle_heading,
        base_align_weight_setting=getattr(robot, 'ik_base_align_w', None),
        vehicle_heading_world=heading, joint_names=tuple(robot.arm.joints), limits=config['limits'],
        tool_position_constraint=None if position_constraint is None else position_constraint.as_payload(),
        collision_validation=config.get('collision_validation', 'swept'),
        motion_weights=config.get('motion_weights', DEFAULT_MOTION_WEIGHTS),
        heading_preference_weight=config.get('heading_preference_weight', DEFAULT_HEADING_PREFERENCE_WEIGHT),
        time_limit_sec=PLANNING_BUDGET_SEC, position_tolerance_m=robot.ik_position_tolerance,
        orientation_tolerance_rad=robot.ik_orientation_tolerance,
        model_revision=hashlib.sha256(json.dumps(config['model_profile'], sort_keys=True,
            separators=(',', ':'), allow_nan=False).encode()).hexdigest(), scene_revision=scene_revision(backend))
    try:
        request = WholeBodyPlanningRequest(robot.prefix, robot.world_frame, robot._state_stamp_ns,
            start, goal, tuple(robot.arm.joints), WholeBodyLimits(**config['limits']),
            json.dumps(config['model_profile']), scene_revision(backend), time_limit=PLANNING_BUDGET_SEC,
            **({'motion_weights': config['motion_weights']} if 'motion_weights' in config else {}),
            vehicle_heading=heading, base_align_weight=robot.ik_base_align_w,
            heading_mode=robot.vehicle_path_yaw_mode,
            tool_position_constraint=position_constraint,
            collision_validation=config.get('collision_validation', 'swept'),
            heading_preference_weight=config.get('heading_preference_weight', DEFAULT_HEADING_PREFERENCE_WEIGHT),
            position_tolerance=robot.ik_position_tolerance, orientation_tolerance=robot.ik_orientation_tolerance)
    except (ValueError, RuntimeError) as error:
        trace.emit('rejected', warning=True, stage='request_validation', reason=str(error))
        raise
    deadline = started+request.time_limit
    obstacles = static_obstacles(backend, robot)
    if not backend.fcl_world.update_from_tf(backend.tf_buffer, rclpy.time.Time()):
        raise ValueError('Collision frames unavailable')
    environment = {b['frame']: (b['fcl_obj'].getRotation(), b['fcl_obj'].getTranslation())
                   for b in backend.fcl_world.bodies_env}
    auxiliary, auxiliary_frames = {}, {}
    joints = {joint.get('name'): joint for joint in ET.fromstring(backend.urdf_string).findall('joint')}
    parents = {joint.find('parent').get('link') for joint in joints.values()}

    def auxiliary_transform(parent, child, *, include_rotation=True):
        try:
            transform = backend.tf_buffer.lookup_transform(parent, child, rclpy.time.Time())
        except TransformException as error:
            raise ValueError(f'Auxiliary collision frame unavailable: {child}') from error
        rotation, point = transform.transform.rotation, transform.transform.translation
        matrix = np.eye(4)
        if include_rotation:
            matrix[:3, :3] = Rotation.from_quat([rotation.x, rotation.y, rotation.z, rotation.w]).as_matrix()
        matrix[:3, 3] = [point.x, point.y, point.z]
        return matrix

    def grasper_joint(name):
        seen = set()
        while joints[name].find('mimic') is not None:
            if name in seen:
                raise ValueError('Cycle in auxiliary mimic joints')
            seen.add(name)
            name = joints[name].find('mimic').get('joint')
        return name in robot.arm.grasper

    for joint in joints.values():
        name, child = joint.get('name'), joint.find('child').get('link')
        if joint.get('type') == 'fixed' or name in request.joint_names or not child.startswith(robot.prefix):
            continue
        parent = joint.find('parent').get('link')
        auxiliary[name] = auxiliary_transform(parent, child)
        if not grasper_joint(name):
            swept = joint.get('type') == 'continuous' and child not in parents
            auxiliary_frames[name] = (parent, child, swept)
    captured_grasper = np.array(state['grasper_q'], float)
    guard = _capture_execution_guard(backend, robot, request, obstacles,
                                     auxiliary, auxiliary_frames, auxiliary_transform)

    def accept(payload):
        try:
            if not _target_is_current(backend, robot, target_revision):
                raise ValueError('Task target changed during whole-body planning')
            result = MotionPlanResult.from_whole_body_payload(payload)
            sampler = _admit_sampler(result, request, robot._ik_resource_directory)
            display = payload.get('display_paths')
            display_paths = None
            if display is not None:
                if not isinstance(display, dict) or set(display) != {'vehicle', 'tool'}:
                    raise ValueError('Invalid whole-body display samples')
                vehicle_path = np.asarray(display['vehicle'], dtype=float)
                tool_path = np.asarray(display['tool'], dtype=float)
                if (vehicle_path.ndim != 2 or vehicle_path.shape[1:] != (3,)
                        or len(vehicle_path) < 2 or len(vehicle_path) > len(sampler.times)+201
                        or tool_path.shape != vehicle_path.shape
                        or not np.isfinite(np.r_[vehicle_path, tool_path]).all()
                        or not np.allclose(vehicle_path[[0, -1]], sampler.configurations[[0, -1], :3],
                                           atol=1e-9, rtol=0)):
                    raise ValueError('Invalid whole-body display samples')
                display_paths = vehicle_path, tool_path
            trace.emit('solver_output', status='success', diagnostics=result.metadata,
                       trajectory=trajectory_summary(sampler))
            def validate_start():
                guard()
                if not robot.execution_gate.ready() or not robot.task_based_controller:
                    raise ValueError('Whole-body admission requires task mode and fresh feedback')
                current = robot._pose_from_state_in_frame(robot.world_frame)
                if current is None:
                    raise ValueError('Whole-body admission world pose unavailable')
                p, q = robot._pose_to_xyz_quat_wxyz(current)
                angle = (Rotation.from_quat(q[[1, 2, 3, 0]]).inv()
                         * Rotation.from_quat(quaternion[[1, 2, 3, 0]])).magnitude()
                now = robot.get_state()
                if (np.linalg.norm(p-xyz) > START_POSITION_TOLERANCE_M or angle > START_ANGLE_TOLERANCE_RAD
                        or np.max(np.abs(np.asarray(now['q'])-start.arm_position)) > START_JOINT_TOLERANCE_RAD
                        or not measured_start_is_settled(_with_settling_velocity(robot, now))
                        or not np.allclose(now['grasper_q'], captured_grasper,
                                           atol=AUXILIARY_POSITION_TOLERANCE_M, rtol=0)):
                    raise ValueError('Measured whole-body start moved during planning')
                if request.tool_position_constraint is not None:
                    measured = replace(start, vehicle_pose=np.r_[p, q], arm_position=now['q'])
                    if not request.tool_position_constraint.contains(_tool_pose(robot, measured)[:3]):
                        raise ValueError('Measured tool moved outside the requested position region during planning')
                if monotonic() >= deadline:
                    raise ValueError('Whole-body admission exceeded the preparation deadline')
            validate_start()
            result.metadata['backend_preparation_seconds'] = monotonic()-started
            planner = getattr(robot, 'planner', None)
            def committed():
                trace.emit('accepted',
                    final_vehicle_world_xyz_quat_wxyz=sampler.configurations[-1,:7],
                    final_arm_edcb_rad=sampler.configurations[-1,7:],
                    duration_sec=sampler.duration, evidence=result.metadata)

            _prepare_reference(backend, robot, target_revision, sampler, guard, captured_grasper,
                               result.metadata, planner, display_paths, trace.request_id,
                               validate_start=validate_start, on_commit=committed)
            try:
                trace.emit('prepared', start_vehicle_world_xyz_quat_wxyz=sampler.configurations[0,:7],
                    final_vehicle_world_xyz_quat_wxyz=sampler.configurations[-1,:7],
                    final_arm_edcb_rad=sampler.configurations[-1,7:], duration_sec=sampler.duration)
                robot.node.get_logger().info('Whole-body trajectory prepared for the next control tick; '
                    f'preparation={result.metadata["total_preparation_seconds"]:.3f}s')
            except Exception as error:
                robot.node.get_logger().warning(f'Whole-body preparation diagnostic unavailable: {error}')
        except (RuntimeError, ValueError) as error:
            trace.emit('rejected', warning=True, stage='admission', reason=str(error))
            robot.node.get_logger().warning(f'Whole-body trajectory rejected; previous reference retained: {error}')

    remaining = deadline-monotonic()
    if remaining <= 0:
        raise ValueError('Whole-body state/scene capture exceeded the preparation deadline')
    return robot._submit_planning_request('whole_body',
        dict(request=request.as_payload(), environment=environment, obstacles=obstacles,
             auxiliary=auxiliary, diagnostic_id=trace.request_id, planner=config['planner']),
        accept, timeout=remaining, diagnostic_id=trace.request_id)


def _prepare_reference(backend, robot, target_revision, sampler, guard, grasper,
                   metadata, planner, display_paths, request_id, *, validate_start, on_commit=None):
    """Prepare a candidate for the execution session to commit on its next tick."""
    if not _target_is_current(backend, robot, target_revision):
        raise ValueError('Task target changed during whole-body planning')
    if not robot.execution_gate.ready():
        raise ValueError('Whole-body preparation requires fresh feedback and active controllers')
    robot._pending_whole_body_reference = dict(
        backend=backend, target_revision=target_revision, sampler=sampler,
        guard=guard, grasper=grasper, metadata=metadata,
        request_id=request_id, validate_start=validate_start, on_commit=on_commit,
        reference_revision=getattr(robot, 'motion_reference_revision', 0),
        request_revision=getattr(robot, 'motion_request_revision', 0))
    if display_paths is not None and planner is not None:
        try:
            planner.set_task_plan(*display_paths, timed=True)
        except Exception as error:
            robot.node.get_logger().warning(f'Whole-body preview unavailable: {error}')
    robot.enable_planner_output()
