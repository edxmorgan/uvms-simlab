"""Single control-loop owner for joint- and task-space trajectory execution.

Planners supply pure continuous evaluators. This owner advances one selected
plan with the control clock, applies one coherent sample, and preserves live
whole-body guards through final hold. Observers never call these operations.

InteractiveControlsNode owns a SingleThreadedExecutor. Scene/configuration,
cancellation, action completions, reference replacements and this synchronous
control tick therefore share one mutation owner. The target lock also protects
external target edits. The joystick listener only queues teleoperation inputs.
"""
from contextlib import nullcontext

import numpy as np
from simlab.reference_runtime import stamp_message


def advance_reference(robot, state):
    pending = getattr(robot, '_pending_whole_body_reference', None)
    if pending is None:
        return _advance_reference(robot, state)
    backend = pending['backend']
    admission = getattr(backend, 'admit_task_target', None)
    context = (admission(robot, pending['target_revision'])
               if callable(admission) else nullcontext())
    try:
        with context:
            from simlab.whole_body_execution import _target_is_current
            if not _target_is_current(backend, robot, pending['target_revision']):
                raise ValueError('Task target changed before first reference sample')
            if (getattr(robot, 'motion_reference_revision', 0) != pending['reference_revision']
                    or getattr(robot, 'motion_request_revision', 0) != pending['request_revision']):
                raise ValueError('Reference owner changed before first reference sample')
            pending['validate_start']()
            robot._pending_whole_body_reference = None
            _commit_reference(backend, robot, pending['target_revision'], pending['sampler'],
                               pending['guard'], pending['grasper'], pending['metadata'],
                               None, None, pending['request_id'])
            reference = _advance_reference(robot, state)
            gate = getattr(robot, 'execution_gate', None)
            if gate is not None and not gate.allows_output():
                robot._whole_body_motion['clock'] = None
                robot._whole_body_motion['previous'] = None
            observer = pending.get('on_commit')
            if observer is not None:
                try:
                    observer()
                except Exception as error:
                    robot.node.get_logger().warning(f'Whole-body commit diagnostic unavailable: {error}')
            return reference
    except (ValueError, RuntimeError) as error:
        # A stale prepared result has never owned a reference command.
        if getattr(robot, '_pending_whole_body_reference', None) is pending:
            robot._pending_whole_body_reference = None
            robot.node.get_logger().warning(f'Prepared whole-body reference rejected: {error}')
            return _advance_reference(robot, state)
        raise


def _advance_reference(robot, state):
    motion = getattr(robot, '_whole_body_motion', None)
    trajectory = getattr(robot, 'vehicle_cart_traj', None)
    if motion is None and (getattr(robot, 'task_based_controller', False)
            or trajectory is None or not trajectory.active
            or getattr(trajectory, 'reference_sampler', None) is None):
        return None
    if motion is not None:
        from simlab.whole_body_execution import AUXILIARY_POSITION_TOLERANCE_M
        motion['guard']()
        if not np.allclose(state['grasper_q'],motion['grasper'],
                           atol=AUXILIARY_POSITION_TOLERANCE_M,rtol=0):
            raise ValueError('Auxiliary grasper moved more than 1 mm from the whole-body collision snapshot')
        now = robot._execution_now()
        if motion['clock'] is None:
            motion['clock'] = now
        if motion['previous'] is not None and now < motion['previous']:
            raise ValueError('Whole-body reference clock moved backwards')
        motion['previous'] = now
        elapsed = min(now-motion['clock'],motion['sampler'].duration)
        reference = (motion['reference'] if motion.get('finished') and motion.get('reference') is not None
                     else motion['sampler'].sample(elapsed))
        motion['finished'] = elapsed == motion['sampler'].duration
    else:
        now = robot._execution_now()
        if trajectory.execution_start is None:
            trajectory.execution_start = now
        elapsed = now-trajectory.execution_start
        if elapsed < trajectory.elapsed:
            raise ValueError('Vehicle reference clock moved backwards')
        reference = trajectory.reference_at(elapsed)
    converted = robot.world_nwu_to_map_ned(reference.vehicle_pose[:3],reference.vehicle_pose[3:])
    if converted is None:
        raise ValueError('Reference frame conversion unavailable')
    xyz,rpy = converted
    rpy = np.asarray(rpy).copy()
    rpy[2] = robot.normalize_angle(float(rpy[2]),float(robot.pose_command[5]))
    robot.pose_command = np.r_[xyz,rpy].tolist()
    robot.body_vel_command = reference.body_velocity.tolist()
    robot.body_acc_command = reference.body_acceleration.tolist()
    if motion is not None:
        robot.arm.q_command = reference.arm_position.tolist()
        robot.arm.dq_command = reference.arm_velocity.tolist()
        robot.arm.ddq_command = reference.arm_acceleration.tolist()
    stamp_ns = getattr(robot,'_control_ros_stamp_ns',None)
    if stamp_ns is None:
        stamp_ns = robot.node.get_clock().now().nanoseconds
    robot._reference_world_pose = reference.vehicle_pose
    robot._reference_stamp_ns = stamp_ns
    if motion is not None:
        motion['reference'] = reference
        motion['sample_stamp'] = stamp_message(stamp_ns)
    return reference


def _commit_reference(backend, robot, target_revision, sampler, guard, grasper,
                      metadata, planner, display_paths, request_id):
    """Commit from the serialized control callback before selecting its sample."""
    from simlab.whole_body_execution import _target_is_current
    admission = getattr(backend, 'admit_task_target', None)
    context = admission(robot, target_revision) if callable(admission) else nullcontext()
    with context:
        if not _target_is_current(backend, robot, target_revision):
            raise ValueError('Task target changed during whole-body planning')
        if not robot.authorize_motion():
            raise ValueError('Whole-body execution was not authorized by the execution gate')
        robot.vehicle_cart_traj.active = False
        robot.arm.grasp_command = float(grasper[0])
        robot._whole_body_motion = dict(sampler=sampler, clock=None, previous=None, guard=guard,
                                       grasper=grasper, finished=False, metadata=metadata)
        if display_paths is not None and planner is not None:
            planner.set_task_plan(*display_paths, timed=True)
        robot.motion_reference_revision = getattr(robot, 'motion_reference_revision', 0)+1
        robot._reference_plan_id = request_id
        robot.enable_planner_output()
