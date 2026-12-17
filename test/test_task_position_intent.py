"""User targets stay authoritative across planning and orientation edits."""
import copy
import hashlib
import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from geometry_msgs.msg import Pose
from scipy.spatial.transform import Rotation

from simlab.uvms_backend import UVMSBackendCore


def setup_target():
    robot = SimpleNamespace(k_robot=0, prefix='robot_1_', ik_position_tolerance=.01,
        task_based_controller=True, task_pose_in_world=object(), sim_reset_hold=False,
        _whole_body_configuration=None, solve_inverse_kinematics_wrt_world_frame=Mock())
    backend = UVMSBackendCore.__new__(UVMSBackendCore)
    backend.robot_selected = robot
    pose = Pose(); pose.orientation.w = 1.; pose.position.z = -2.
    backend._robot_targets = {0:[copy.deepcopy(pose) for _ in range(3)]}
    backend._clip_pose_to_environment_bounds = lambda value:(copy.deepcopy(value),False)
    backend.on_targets_reset = None
    backend.node = SimpleNamespace(get_logger=lambda:Mock())
    return backend, robot, pose


def rotate(pose):
    pose = copy.deepcopy(pose)
    pose.orientation.x,pose.orientation.y,pose.orientation.z,pose.orientation.w = Rotation.from_euler('y',.4).as_quat()
    return pose


def test_orientation_edit_preserves_target_and_invalidates_old_admission():
    backend,robot,pose=setup_target()
    _,revision=backend.capture_task_target(robot)
    requested=rotate(pose)
    assert backend.set_task_target_world(robot,requested)[0]
    assert not backend.task_target_is_current(robot,revision)
    robot.get_state=Mock(side_effect=AssertionError('editing a target must not read tracking'))
    assert backend.get_robot_targets(robot)[2]==requested
    moved=copy.deepcopy(requested); moved.position.x=1.5
    assert backend.set_task_target_world(robot,moved)[0]
    assert backend.get_robot_targets(robot)[2]==moved


def test_replan_dispatch_preserves_user_target_and_generation(monkeypatch):
    from simlab import whole_body_execution as execution
    backend,robot,pose=setup_target()
    requested=rotate(pose); requested.position.x=1.5
    backend.set_task_target_world(robot,requested)
    robot._whole_body_configuration={'planner':'WholeBodyRRTConnect'}
    target,revision=backend.capture_task_target(robot)
    dispatch=Mock(return_value=True)
    monkeypatch.setattr(execution,'plan',dispatch)
    assert backend.plan_task_trajectory(robot)
    dispatch.assert_called_once_with(backend,robot)
    assert backend.get_robot_targets(robot)[2]==target==requested
    assert backend.task_target_is_current(robot,revision)


@pytest.mark.parametrize('accepted',[True,False])
@pytest.mark.parametrize('edit',['orientation','position','both','position_then_orientation','unchanged'])
def test_endpoint_mode_never_overrides_selected_planner(monkeypatch,accepted,edit):
    from simlab import whole_body_execution as execution
    backend,robot,pose=setup_target()
    requested=copy.deepcopy(pose)
    if edit in ('position','both','position_then_orientation'):
        requested.position.x=1.5
    if edit=='position_then_orientation':
        backend.set_task_target_world(robot,requested)
    if edit in ('orientation','both','position_then_orientation'):
        requested=rotate(requested)
    backend.set_task_target_world(robot,requested)
    robot.solve_inverse_kinematics_wrt_world_frame.return_value=accepted
    default=Mock(side_effect=AssertionError('endpoint selection must not construct whole-body configuration'))
    dispatch=Mock(side_effect=AssertionError('endpoint selection must not dispatch whole-body planning'))
    monkeypatch.setattr(execution,'default_configuration',default)
    monkeypatch.setattr(execution,'plan',dispatch)
    assert backend.plan_task_trajectory(robot) is accepted
    default.assert_not_called();dispatch.assert_not_called()
    call=robot.solve_inverse_kinematics_wrt_world_frame.call_args
    assert call.args==(requested,)
    with call.kwargs['target_admission']():pass
    assert robot._whole_body_configuration is None
    changed=copy.deepcopy(pose);changed.position.x=-1.
    backend.set_task_target_world(robot,changed)
    with pytest.raises(ValueError,match='changed'):
        with call.kwargs['target_admission']():pytest.fail('stale target admitted')


def test_target_edit_away_and_back_invalidates_old_admission():
    backend,robot,pose=setup_target()
    requested=rotate(pose)
    backend.set_task_target_world(robot,requested)
    _,revision=backend.capture_task_target(robot)
    backend.set_task_target_world(robot,pose)
    backend.set_task_target_world(robot,requested)
    with pytest.raises(ValueError,match='changed'):
        with backend.admit_task_target(robot,revision):
            pytest.fail('An obsolete plan must not acquire target admission')


def test_endpoint_mode_stays_selected_inside_target_position_region(monkeypatch):
    from simlab import whole_body_execution as execution
    backend,robot,pose=setup_target()
    robot.world_frame='map'
    robot._pose_from_state_in_frame=Mock(return_value=pose)
    robot._pose_to_xyz_quat_wxyz=Mock(return_value=(np.zeros(3),np.array([1.,0.,0.,0.])))
    robot.get_state=Mock(return_value={'q':np.zeros(4)})
    monkeypatch.setattr(execution,'default_configuration',Mock(return_value={'planner':'WholeBodyRRTConnect'}))
    dispatch=Mock(return_value=True)
    monkeypatch.setattr(execution,'plan',dispatch)
    assert backend.plan_task_trajectory(robot)
    dispatch.assert_not_called()
    robot._pose_from_state_in_frame.assert_not_called()
    robot.solve_inverse_kinematics_wrt_world_frame.assert_called_once()
    assert robot._whole_body_configuration is None


def test_target_pose_observers_cannot_mutate_authoritative_state():
    backend,robot,pose=setup_target()
    backend.set_task_target_world(robot,rotate(pose))
    target,revision=backend.capture_task_target(robot)
    observed=backend.target_world_endeffector_pose
    observed.position.x=999.
    assert backend.target_world_endeffector_pose==target
    assert backend.task_target_is_current(robot,revision)


@pytest.mark.parametrize('active_profile',['','dory_alpha'])
def test_switch_to_endpoint_stops_whole_body_dispatch_and_preserves_model(monkeypatch,active_profile):
    from simlab import whole_body_execution as execution
    from simlab.controller_profiles import arm_model_configuration
    from simlab.motion_planning.whole_body import (
        WholeBodyPlanningRequest,WholeBodyLimits,WholeBodyReference)
    backend,robot,pose=setup_target()
    geometry=arm_model_configuration(execution.get_package_share_directory('simlab'))
    bounds=np.asarray(geometry['joint_limits'])
    robot.arm=SimpleNamespace(joints=tuple(f'robot_1__axis_{name}' for name in 'edcb'))
    robot.ik_joint_lower,robot.ik_joint_upper=bounds[:,0],bounds[:,1]
    robot.ik_joint_velocity=np.full(4,.3)
    robot.active_dynamics_profile=active_profile
    robot.execution_gate=SimpleNamespace(simulated_components={'vehicle','manipulator'})
    robot._whole_body_motion=None
    robot._motion_calculation=None
    backend.fcl_world=SimpleNamespace(env_xyz_bounds=(-10,10,-10,10,-8,0))
    assert execution.configure(backend,robot,'WholeBodyRRTConnect')[0]
    selected=robot._whole_body_configuration
    assert isinstance(selected['model_profile'],dict)
    assert execution.configure(backend,robot,'endpoint')[0]
    backend.set_task_target_world(robot,rotate(pose))
    dispatch=Mock(return_value=True)
    monkeypatch.setattr(execution,'plan',dispatch)
    assert backend.plan_task_trajectory(robot)
    dispatch.assert_not_called()
    robot.solve_inverse_kinematics_wrt_world_frame.assert_called_once()
    assert robot._whole_body_configuration is None
    config=selected
    start=WholeBodyReference([0,0,-2,1,0,0,0],np.zeros(6),np.zeros(6),
        [3.1,.7,.4,2.1],np.zeros(4),np.zeros(4))
    request=WholeBodyPlanningRequest(robot.prefix,'world',1,start,[0,0,-2,1,0,0,0],
        robot.arm.joints,WholeBodyLimits(**config['limits']),json.dumps(config['model_profile']),'scene')
    restored=WholeBodyPlanningRequest.from_payload(json.loads(json.dumps(request.as_payload())))
    expected=hashlib.sha256(json.dumps(selected['model_profile'],sort_keys=True,
        separators=(',',':'),allow_nan=False).encode()).hexdigest()
    assert restored.model_revision==request.model_revision==expected
    assert restored.model_profile==selected['model_profile']
