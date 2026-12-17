"""Immediate scene admission checks must survive hot-path optimizations."""
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from simlab import whole_body_execution as execution
from simlab.reference_execution import _commit_reference



@pytest.mark.parametrize('finished',[False,True])
def test_replan_settles_before_capture_and_preserves_user_target(monkeypatch,finished):
    revision=object()
    target=np.array([1.,2.,-3.,1.,0.,0.,0.])
    guard=Mock(side_effect=AssertionError('Previous region must not gate a new target'))
    robot=NS(_whole_body_configuration={'planner':'WholeBodyRRTConnect'},_motion_calculation=None,
        execution_gate=NS(simulated_components={'vehicle','manipulator'}, ready=lambda:True,startup_paused=False,authorized=True,allows_output=lambda:True),
        _cancel_planning_settle=Mock(),planner_action_client=NS(cancel_active_goal=Mock()),
        vehicle_cart_traj=NS(active=True),_whole_body_motion={'finished':finished,'guard':guard},
        hold_pose_with_feedback=Mock(),authorize_motion=Mock(return_value=True),
        _wait_for_feedback_settle=Mock(return_value=True))
    current=[True]
    backend=NS(scene_transition=False,capture_task_target=lambda _:(target.copy(),revision),
        task_target_is_current=lambda *_:current[0])
    monkeypatch.setattr(execution,'ready',lambda *_:True)
    monkeypatch.setattr(execution,'scene_revision',lambda _:'scene')
    monkeypatch.setattr(execution,'_tool_pose',
        Mock(side_effect=AssertionError('Constraint capture must wait for settled feedback')))
    dispatch=Mock(return_value=True)
    monkeypatch.setattr(execution,'_plan_from_settled_state',dispatch)
    assert execution.plan(backend,robot)
    robot.hold_pose_with_feedback.assert_called_once_with(preserve_attitude=True)
    guard.assert_not_called()
    dispatch.assert_not_called()
    submit,_,valid=robot._wait_for_feedback_settle.call_args.args
    assert valid() and submit()
    args=dispatch.call_args.args
    assert args[:2]==(backend,robot)
    np.testing.assert_array_equal(args[2],target)
    assert dispatch.call_args.kwargs==dict(position_constraint=None,target_revision=revision)
    current[0]=False
    assert not valid()



def test_stale_settled_target_rejects_before_fk_or_request_creation(monkeypatch):
    state=dict(body_vel=np.zeros(6),body_acc=np.zeros(6),q=np.zeros(4),dq=np.zeros(4),ddq=np.zeros(4))
    robot=NS(_whole_body_configuration={},execution_gate=NS(simulated_components={'vehicle','manipulator'}, ready=lambda:True),world_frame='world',
        get_state=lambda:state,_pose_from_state_in_frame=lambda _:object(),
        _pose_to_xyz_quat_wxyz=lambda _:(np.array([0.,0.,-2.]),np.array([1.,0.,0.,0.])))
    backend=NS(scene_transition=False,task_target_is_current=lambda *_:False)
    monkeypatch.setattr(execution,'ready',lambda *_:True)
    source,request=Mock(),Mock()
    monkeypatch.setattr(execution,'_tool_pose',source)
    monkeypatch.setattr(execution,'WholeBodyPlanningRequest',request)
    with pytest.raises(ValueError,match='Task target changed'):
        execution._plan_from_settled_state(backend,robot,'obsolete target',target_revision=object())
    source.assert_not_called()
    request.assert_not_called()



def test_target_changed_after_validation_cannot_authorize_or_install_reference():
    robot=NS(authorize_motion=Mock(),enable_planner_output=Mock(),_whole_body_motion='previous')
    backend=NS(task_target_is_current=lambda *_:False)
    with pytest.raises(ValueError,match='Task target changed'):
        _commit_reference(backend,robot,object(),object(),object(),[0.],{},None,None,'request')
    robot.authorize_motion.assert_not_called()
    robot.enable_planner_output.assert_not_called()
    assert robot._whole_body_motion == 'previous'



def test_planning_velocity_window_accepts_noisy_hold_and_rejects_motion():
    window = execution.PlanningVelocityWindow()
    # Alternating rate noise exceeds the raw gate on every sample.
    for i in range(101):
        noisy = np.array([.008, 0., 0., 0., .01, 0.]) * (-1)**i
        window.add(i * 10_000_000, 1, noisy, np.zeros(6))
    state = dict(body_vel=noisy, dq=np.zeros(4))
    assert not execution.measured_start_is_settled(state)
    state = execution._with_settling_velocity(NS(_planning_velocity_window=window), state)
    np.testing.assert_allclose(state['settling_body_vel'], 0., atol=1e-12)
    assert execution.measured_start_is_settled(state)
    state['body_vel'] = [.03, 0., 0., 0., 0., 0.]
    assert not execution.measured_start_is_settled(state)

    # A new simulation state cannot borrow old quiet samples.
    drifting = np.array([.003, 0., 0., 0., 0., 0.])
    window.add(1_010_000_000, 2, drifting, np.zeros(6))
    assert window.summary() is None
    for i in range(102, 202):
        window.add(i * 10_000_000, 2, drifting, np.zeros(6))
    state['body_vel'] = drifting
    state = execution._with_settling_velocity(NS(_planning_velocity_window=window), state)
    assert not execution.measured_start_is_settled(state)

    # A move out and back can have zero net velocity and still exceed the pose budget.
    for i in range(101):
        pose = np.array([.006 * np.sin(np.pi * i / 100.), 0., 0., 0., 0., 0.])
        velocity = np.array([.006 * np.pi * np.cos(np.pi * i / 100.), 0., 0., 0., 0., 0.])
        window.add((202 + i) * 10_000_000, 3, velocity, pose)
    state['body_vel'] = velocity
    state = execution._with_settling_velocity(NS(_planning_velocity_window=window), state)
    np.testing.assert_allclose(state['settling_body_vel'], 0., atol=1e-12)
    assert not execution.measured_start_is_settled(state)
