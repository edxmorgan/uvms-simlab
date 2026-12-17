"""Immediate scene admission checks must survive hot-path optimizations."""
import copy
from contextlib import contextmanager
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from simlab import whole_body_execution as execution
from simlab.reference_execution import _commit_reference
from simlab.dynamic_world import DynamicObstacleState


def captured_guard():
    obstacle = DynamicObstacleState('box', np.array([1., 2., -3.]), np.eye(3),
        np.eye(3), np.zeros(3), np.zeros(3), 1, (.1, .1, .1))
    world = NS(obstacles={'box': obstacle}, error=None)
    world.availability_error = lambda **_: world.error
    world.snapshot = Mock(return_value=world)
    backend = NS(scene_transition=False, urdf_string='<robot name="guard"/>', dynamic_world=world)
    config = {'limits': {'velocity': [1., 2.]}, 'profile': {'mass': 10.}}
    robot = NS(prefix='robot_1_', _whole_body_configuration=config)
    request = NS(scene_revision=execution.scene_revision(backend))
    transforms = {name: np.eye(4) for name in ('camera', 'rotor')}
    calls = []

    def transform(parent, child, *, include_rotation=True):
        calls.append((child, include_rotation))
        return transforms[child]

    guard = execution._capture_execution_guard(backend, robot, request,
        execution.static_obstacles(backend, robot),
        {key: value.copy() for key, value in transforms.items()},
        {'camera': ('base', 'camera', False), 'rotor': ('base', 'rotor', True)}, transform)
    world.snapshot.reset_mock()
    return guard, backend, robot, obstacle, transforms, calls


def test_fresh_robot_initializes_selection_and_guard_rejects_configuration_change(monkeypatch):
    from simlab.robot import Robot

    # Isolate ROS/model setup, retaining the real Robot-owned lifecycle state.
    monkeypatch.setattr(Robot, '_initialize', lambda robot, *args: setattr(robot, 'prefix', 'robot_1_'))
    robot = Robot(Mock(), None, 0, 4, 'robot_1_')
    world = NS(obstacles={}, availability_error=lambda **_: None)
    backend = NS(scene_transition=False, urdf_string='<robot name="fresh"/>', dynamic_world=world)
    request = NS(scene_revision=execution.scene_revision(backend))

    # Constructor-owned selection exists before configuration. The guard also
    # invalidates a subsequent selection change; this does not admit a plan.
    guard = execution._capture_execution_guard(backend, robot, request, [], {}, {}, Mock())
    guard()
    robot._whole_body_configuration = {'planner': 'WholeBodyRRTConnect'}
    with pytest.raises(ValueError, match='scene or configuration changed'):
        guard()


@pytest.mark.parametrize('change', [
    'nested configuration', 'scene text', 'scene transition', 'stale snapshot',
    'obstacle translation', 'obstacle rotation', 'obstacle velocity',
    'auxiliary translation', 'auxiliary rotation', 'rotor translation',
    'nonfinite auxiliary translation', 'missing auxiliary frame',
])
def test_guard_rejects_mutation_on_the_next_control_tick(change):
    guard, backend, robot, obstacle, transforms, _ = captured_guard()
    guard()
    if change == 'nested configuration':
        robot._whole_body_configuration['limits']['velocity'][0] = 9.
    elif change == 'scene text':
        backend.urdf_string = '<robot name="new"/>'
    elif change == 'scene transition':
        backend.scene_transition = True
    elif change == 'stale snapshot':
        backend.dynamic_world.error = 'stale dynamic obstacle snapshot'
    elif change == 'obstacle translation':
        obstacle.center_world[0] += .01
    elif change == 'obstacle rotation':
        obstacle.obstacle_to_world_rotation[:] = Rotation.from_euler('z', .1).as_matrix()
    elif change == 'obstacle velocity':
        obstacle.linear_velocity_world[0] = .01
    elif change == 'auxiliary translation':
        transforms['camera'][0, 3] = .002
    elif change == 'auxiliary rotation':
        transforms['camera'][:3, :3] = Rotation.from_euler('x', .02).as_matrix()
    elif change == 'rotor translation':
        transforms['rotor'][0, 3] = .002
    elif change == 'nonfinite auxiliary translation':
        transforms['camera'][0, 3] = np.nan
    elif change == 'missing auxiliary frame':
        del transforms['rotor']
    with pytest.raises((ValueError, KeyError)):
        guard()
    backend.dynamic_world.snapshot.assert_not_called()


def test_guard_allows_equivalent_configuration_and_swept_rotor_rotation():
    guard, backend, robot, _, transforms, calls = captured_guard()
    robot._whole_body_configuration = copy.deepcopy(robot._whole_body_configuration)
    transforms['rotor'][:3, :3] = Rotation.from_euler('z', 2.).as_matrix()
    guard()
    assert calls == [('camera', True), ('rotor', False)]
    backend.dynamic_world.snapshot.assert_not_called()


def test_unchanged_urdf_hash_is_cached_without_hiding_replacement(monkeypatch):
    execution._description_revision.cache_clear()
    original = execution.hashlib.sha256
    hasher = Mock(wraps=original)
    monkeypatch.setattr(execution.hashlib, 'sha256', hasher)
    backend = NS(urdf_string='<robot name="first"/>')
    first = execution.scene_revision(backend)
    for _ in range(20):
        assert execution.scene_revision(backend) == first
    assert hasher.call_count == 1
    backend.urdf_string = '<robot name="second"/>'
    assert execution.scene_revision(backend) != first
    assert hasher.call_count == 2


def sampler_admission_fixture(monkeypatch, *, constrained=True):
    from simlab.motion_planning.whole_body import WholeBodyReference, ToolPositionConstraint
    start = WholeBodyReference([1., 2., -3., 1., 0., 0., 0.], np.zeros(6), np.zeros(6),
                              [3.1, .7, .4, 2.1], np.zeros(4), np.zeros(4))
    constraint = ToolPositionConstraint([1.2, 2., -3.1], .01) if constrained else None
    request = NS(model_revision='model', scene_revision='scene', start=start, frame_id='world',
                 joint_names=('e','d','c','b'),
                 tool_position_constraint=constraint)
    result = NS(metadata=dict(model_revision='model', scene_revision='scene'), frame_id='world',
                joint_names=('e','d','c','b'),
                trajectory_representation={'type': 'test-owned-curve'})
    sampler = NS(sample=Mock(return_value=start),
                 position_constraint=None if constraint is None else constraint.as_payload())
    factory = Mock(return_value=sampler)
    monkeypatch.setattr(execution, 'trajectory_from_payload', factory)
    return request, result, sampler, factory


def test_curve_admission_uses_one_factory_and_preserves_constraint(monkeypatch):
    request, result, sampler, factory = sampler_admission_fixture(monkeypatch)
    assert execution._admit_sampler(result, request, '/source/assets') is sampler
    factory.assert_called_once_with(result.trajectory_representation, '/source/assets')
    sampler.sample.assert_called_once_with(0.)


@pytest.mark.parametrize('mutation', ['model', 'scene', 'omitted region', 'larger region',
                                    'different anchor', 'different start'])
def test_curve_admission_rejects_result_that_does_not_belong_to_request(monkeypatch, mutation):
    request, result, sampler, _ = sampler_admission_fixture(monkeypatch)
    if mutation in ('model', 'scene'):
        result.metadata[mutation+'_revision'] = 'stale'
    elif mutation == 'omitted region':
        sampler.position_constraint = None
    elif mutation == 'larger region':
        sampler.position_constraint['radius'] = .02
    elif mutation == 'different anchor':
        sampler.position_constraint['center'][0] += .001
    else:
        from dataclasses import replace
        pose = request.start.vehicle_pose.copy()
        pose[0] += .001
        sampler.sample.return_value = replace(request.start, vehicle_pose=pose)
    with pytest.raises(ValueError):
        execution._admit_sampler(result, request, '/source/assets')


def test_curve_admission_accepts_antipodal_start_quaternion(monkeypatch):
    from dataclasses import replace
    request, result, sampler, _ = sampler_admission_fixture(monkeypatch)
    pose = request.start.vehicle_pose.copy()
    pose[3:] *= -1.
    sampler.sample.return_value = replace(request.start, vehicle_pose=pose)
    assert execution._admit_sampler(result, request, '/source/assets') is sampler


def test_curve_admission_does_not_accept_unrequested_region(monkeypatch):
    request, result, sampler, _ = sampler_admission_fixture(monkeypatch, constrained=False)
    sampler.position_constraint = dict(center=[1., 2., -3.], radius=.01)
    with pytest.raises(ValueError, match='unrequested'):
        execution._admit_sampler(result, request, '/source/assets')


def endpoint_selection_fixture(monkeypatch):
    robot = NS(_whole_body_configuration=None, _motion_calculation=None,
        get_state=lambda:dict(body_vel=np.zeros(6),dq=np.zeros(4)),
        execution_gate=NS(ready=lambda:True,startup_paused=True,authorized=False,
                         simulated_components={'vehicle','manipulator'}))
    backend=NS(scene_transition=False,get_robot_targets=Mock(return_value=(None,None,'target')))
    monkeypatch.setattr(execution,'ready',lambda *_:True)
    dispatch=Mock(return_value=True)
    monkeypatch.setattr(execution,'_plan_from_settled_state',dispatch)
    return backend,robot,dispatch


def test_whole_body_entry_requires_explicit_selection_before_any_capture(monkeypatch):
    backend,robot,dispatch=endpoint_selection_fixture(monkeypatch)
    with pytest.raises(ValueError,match='selected'):
        execution.plan(backend,robot)
    dispatch.assert_not_called()
    backend.get_robot_targets.assert_not_called()


def test_per_request_configuration_cannot_bypass_selected_planner(monkeypatch):
    backend,robot,dispatch=endpoint_selection_fixture(monkeypatch)
    with pytest.raises(TypeError,match='configuration'):
        execution.plan(backend,robot,configuration={'planner':'WholeBodyRRTConnect'})
    dispatch.assert_not_called()
    backend.get_robot_targets.assert_not_called()


def test_settled_capture_requires_explicit_selection_before_measured_state():
    robot=NS(_whole_body_configuration=None,execution_gate=NS(ready=lambda:True,
        simulated_components={'vehicle','manipulator'}),world_frame='world',
        _pose_from_state_in_frame=Mock(side_effect=AssertionError('must reject before state capture')))
    with pytest.raises(ValueError,match='selected'):
        execution._plan_from_settled_state(NS(scene_transition=False),robot,'target')
    robot._pose_from_state_in_frame.assert_not_called()


@pytest.mark.parametrize('entry',['plan','capture'])
def test_whole_body_entry_retains_simulation_only_contract(entry):
    robot=NS(_whole_body_configuration={'planner':'WholeBodyRRTConnect'},
             execution_gate=NS(simulated_components={'manipulator'}))
    with pytest.raises(ValueError,match='all-simulation'):
        if entry=='plan':execution.plan(NS(),robot)
        else:execution._plan_from_settled_state(NS(),robot,'target')


def test_execution_guard_allows_measured_tracking_outside_nominal_tool_region(monkeypatch):
    from simlab.motion_planning.whole_body import ToolPositionConstraint
    region = ToolPositionConstraint([0.,0.,-2.], .01)
    backend = NS(scene_transition=False)
    robot = NS(prefix='robot_1_', world_frame='world', _whole_body_configuration=None,
        _pose_from_state_in_frame=lambda _:object(),
        _pose_to_xyz_quat_wxyz=lambda _: (np.array([0.,0.,-2.]),np.array([1.,0.,0.,0.])),
        get_state=lambda:{'q':[3.1,.7,.4,2.1]})
    request = NS(scene_revision='scene', tool_position_constraint=region)
    monkeypatch.setattr(execution,'scene_revision',lambda _: 'scene')
    monkeypatch.setattr(execution,'static_obstacles',lambda *args,**kwargs:[])
    tool = [0.,0.,-2.,1.,0.,0.,0.]
    monkeypatch.setattr(execution,'_tool_pose',lambda *args:np.array(tool))
    guard = execution._capture_execution_guard(backend,robot,request,[],{},{},Mock())
    guard()
    tool[0] = .011
    guard()
    # Tracking stays with the controller; scene invalidation still stops execution.
    backend.scene_transition = True
    with pytest.raises(ValueError, match='scene or configuration changed'):
        guard()


def test_plan_keeps_declared_tool_constraint_when_measured_start_drifts(monkeypatch):
    from simlab.motion_planning.whole_body import ToolPositionConstraint
    region = ToolPositionConstraint([1., 2., -3.], .01)
    robot = NS(_whole_body_configuration={'planner':'WholeBodyRRTConnect'}, _motion_calculation=None,
               get_state=lambda:dict(body_vel=np.zeros(6),dq=np.zeros(4)),
               execution_gate=NS(simulated_components={'vehicle','manipulator'}, ready=lambda:True, startup_paused=True, authorized=False))
    backend = NS(scene_transition=False, get_robot_targets=lambda _:(None, None, 'target'))
    monkeypatch.setattr(execution, 'ready', lambda *_:True)
    # The explicit constraint is forwarded unchanged, without a region fallback.
    dispatch = Mock(return_value=True)
    monkeypatch.setattr(execution, '_plan_from_settled_state', dispatch)
    assert execution.plan(backend, robot, tool_position_constraint=region)
    dispatch.assert_called_once_with(backend, robot, 'target', position_constraint=region,
                                    target_revision=None)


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


@pytest.mark.parametrize('moving',['body_translation','body_rotation','arm'])
def test_fault_paused_momentum_releases_into_feedback_settling_before_capture(monkeypatch,moving):
    state=dict(body_vel=np.zeros(6),dq=np.zeros(4))
    if moving=='body_translation':
        state['body_vel'][0]=.03
    elif moving=='body_rotation':
        state['body_vel'][3]=.02
    else:
        state['dq'][1]=.04
    original={key:value.copy() for key,value in state.items()}
    gate=NS(simulated_components={'vehicle','manipulator'}, ready=lambda:True,startup_paused=True,authorized=False,releasing=False)
    gate.allows_output=lambda:gate.authorized and not gate.releasing and not gate.startup_paused

    def authorize(**kwargs):
        gate.authorized=True
        gate.releasing=True
        return True

    robot=NS(_whole_body_configuration={},_motion_calculation=None,execution_gate=gate,
        get_state=lambda:state,_cancel_planning_settle=Mock(),
        planner_action_client=NS(cancel_active_goal=Mock()),vehicle_cart_traj=NS(active=False),
        hold_pose_with_feedback=Mock(),authorize_motion=Mock(side_effect=authorize),
        _wait_for_feedback_settle=Mock(return_value=True))
    revision=object()
    backend=NS(scene_transition=False,capture_task_target=lambda _:('user target',revision),
               task_target_is_current=lambda *_:True)
    monkeypatch.setattr(execution,'ready',lambda *_:True)
    monkeypatch.setattr(execution,'scene_revision',lambda _:'scene')
    capture=Mock(return_value=True)
    monkeypatch.setattr(execution,'_plan_from_settled_state',capture)
    assert execution.plan(backend,robot)
    robot.hold_pose_with_feedback.assert_called_once_with(preserve_attitude=True)
    robot.authorize_motion.assert_called_once_with(reset_controller=False)
    capture.assert_not_called()
    for key,value in original.items():
        np.testing.assert_array_equal(state[key],value)
    submit,settled,valid=robot._wait_for_feedback_settle.call_args.args
    assert valid() and not settled()  # Pending release cannot submit planning.
    gate.startup_paused=False;gate.releasing=False
    assert not settled()  # Release preserves momentum; it does not establish rest.
    state['body_vel'][:]=0.;state['dq'][:]=0.
    assert settled()
    assert submit()
    capture.assert_called_once_with(backend,robot,'user target',position_constraint=None,target_revision=revision)


def test_plan_captures_user_target_and_revision_atomically(monkeypatch):
    revision=object()
    robot=NS(_whole_body_configuration={},_motion_calculation=None,
        get_state=lambda:dict(body_vel=np.zeros(6),dq=np.zeros(4)),
        execution_gate=NS(simulated_components={'vehicle','manipulator'}, ready=lambda:True,startup_paused=True,authorized=False))
    backend=NS(scene_transition=False,capture_task_target=Mock(return_value=('target',revision)),
        get_robot_targets=Mock(side_effect=AssertionError('Separate target capture is racy')),
        task_target_revision=Mock(side_effect=AssertionError('Separate revision capture is racy')))
    monkeypatch.setattr(execution,'ready',lambda *_:True)
    dispatch=Mock(return_value=True)
    monkeypatch.setattr(execution,'_plan_from_settled_state',dispatch)
    assert execution.plan(backend,robot)
    backend.capture_task_target.assert_called_once_with(robot)
    dispatch.assert_called_once_with(backend,robot,'target',position_constraint=None,
                                    target_revision=revision)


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


@pytest.mark.parametrize('offset,explicit',[(.009,False),(.02,False),(.02,True)])
def test_settled_request_keeps_user_goal_and_requires_explicit_path_region(monkeypatch,offset,explicit):
    from simlab.motion_planning.whole_body import ToolPositionConstraint
    target=np.array([1.,2.,-3.,1.,0.,0.,0.])
    original=target.copy()
    revision=object()
    state=dict(body_vel=np.zeros(6),body_acc=np.zeros(6),q=[3.1,.7,.4,2.1],dq=np.zeros(4),ddq=np.zeros(4))
    robot=NS(_whole_body_configuration=dict(planner='WholeBodyRRTConnect',limits={},model_profile={}),
        execution_gate=NS(simulated_components={'vehicle','manipulator'}, ready=lambda:True),world_frame='world',prefix='robot_',_state_stamp_ns=1,
        get_state=lambda:state,_pose_from_state_in_frame=lambda _:np.array([0.,0.,-2.,1.,0.,0.,0.]),
        _pose_to_xyz_quat_wxyz=lambda pose:(pose[:3],pose[3:]),ik_tool_axis=[0,0,1],
        ik_align_vehicle_heading=False,ik_base_align_w=1.,ik_position_tolerance=.01,
        ik_orientation_tolerance=.05,arm=NS(joints=('e','d','c','b')),vehicle_path_yaw_mode='free')
    backend=NS(scene_transition=False,task_target_is_current=lambda *_:True)
    source=Mock(return_value=target+np.array([offset,0.,0.,0.,0.,0.,0.]))
    monkeypatch.setattr(execution,'_tool_pose',source)
    monkeypatch.setattr(execution,'ready',lambda *_:True)
    monkeypatch.setattr(execution,'scene_revision',lambda _:'scene')
    monkeypatch.setattr(execution,'TaskSolverDiagnostics',lambda *_:NS(emit=Mock()))
    monkeypatch.setattr(execution,'WholeBodyLimits',lambda **_:object())
    class Captured(Exception):
        pass
    request=Mock(side_effect=Captured)
    monkeypatch.setattr(execution,'WholeBodyPlanningRequest',request)
    region=ToolPositionConstraint(target[:3],.01) if explicit else None
    with pytest.raises(Captured):
        execution._plan_from_settled_state(backend,robot,target,position_constraint=region,
                                         target_revision=revision)
    np.testing.assert_array_equal(target,original)
    np.testing.assert_array_equal(request.call_args.args[4],target)
    actual=request.call_args.kwargs['tool_position_constraint']
    if explicit:
        assert actual is region
        source.assert_not_called()
    else:
        source.assert_not_called()
        assert actual is None


def test_reference_authorization_and_owner_install_share_target_admission_boundary():
    robot=NS(vehicle_cart_traj=NS(active=True),arm=NS(),_whole_body_motion=None)
    revision,sampler,guard=object(),object(),object()
    entered=[]

    @contextmanager
    def admission(selected,token):
        assert selected is robot and token is revision
        entered.append(True)
        yield
        entered.pop()

    def authorize():
        assert entered
        assert robot._whole_body_motion is None
        return True

    def enable():
        assert entered
        assert robot._whole_body_motion['sampler'] is sampler
        assert robot._reference_plan_id == 'request'

    robot.authorize_motion=Mock(side_effect=authorize)
    robot.enable_planner_output=Mock(side_effect=enable)
    backend=NS(admit_task_target=admission,task_target_is_current=lambda *_:True)
    _commit_reference(backend,robot,revision,sampler,guard,[.2],{},None,None,'request')
    assert not entered
    robot.authorize_motion.assert_called_once_with()
    robot.enable_planner_output.assert_called_once_with()
    assert robot._whole_body_motion['clock'] is None
    assert robot._whole_body_motion['guard'] is guard


def test_target_changed_after_validation_cannot_authorize_or_install_reference():
    robot=NS(authorize_motion=Mock(),enable_planner_output=Mock(),_whole_body_motion='previous')
    backend=NS(task_target_is_current=lambda *_:False)
    with pytest.raises(ValueError,match='Task target changed'):
        _commit_reference(backend,robot,object(),object(),object(),[0.],{},None,None,'request')
    robot.authorize_motion.assert_not_called()
    robot.enable_planner_output.assert_not_called()
    assert robot._whole_body_motion == 'previous'


@pytest.mark.parametrize('observer_fails', [False, True])
@pytest.mark.parametrize('mutation', ['target', 'reference', 'request', 'start', 'cancel', None])
def test_prepared_reference_commits_at_first_tick_or_keeps_previous(monkeypatch, mutation, observer_fails):
    from simlab import reference_execution
    revision = object()
    current = [revision]
    entered = []
    previous = {'sampler': 'old'}
    robot = NS(vehicle_cart_traj=NS(active=False), arm=NS(),
               _whole_body_motion=previous, motion_reference_revision=3,
               motion_request_revision=4, execution_gate=NS(simulated_components={'vehicle','manipulator'}, ready=lambda: True, allows_output=lambda: True),
               authorize_motion=Mock(return_value=True),
               enable_planner_output=Mock(), node=Mock())

    @contextmanager
    def admission(selected, token):
        entered.append(True)
        try:
            if current[0] is not token:
                raise ValueError('Task target changed')
            yield
        finally:
            entered.pop()

    backend = NS(admit_task_target=admission,
                 task_target_is_current=lambda _, token: current[0] is token)
    validate = Mock(side_effect=lambda: robot.authorize_motion.assert_not_called())
    committed = Mock(side_effect=RuntimeError('diagnostic unavailable') if observer_fails else None)
    sampler = object()
    execution._prepare_reference(backend, robot, revision, sampler, Mock(), [0.], {},
                                 None, None, 'new', validate_start=validate, on_commit=committed)
    assert robot._whole_body_motion is previous
    robot.authorize_motion.assert_not_called()
    if mutation == 'target':
        current[0] = object()
    elif mutation == 'reference':
        robot.motion_reference_revision += 1
    elif mutation == 'request':
        robot.motion_request_revision += 1
    elif mutation == 'start':
        validate.side_effect = ValueError('Measured start drifted')
    elif mutation == 'cancel':
        from simlab.robot import Robot
        robot.planning_client = NS(cancel=Mock())
        Robot._cancel_motion_calculation(robot)
        robot.planning_client.cancel.assert_called_once()

    def select_sample(selected, state):
        if mutation is None:
            assert entered
            assert selected._whole_body_motion['sampler'] is sampler
        else:
            assert selected._whole_body_motion is previous
        return selected._whole_body_motion

    monkeypatch.setattr(reference_execution, '_advance_reference', select_sample)
    reference_execution.advance_reference(robot, {})
    assert robot._pending_whole_body_reference is None
    assert not entered
    assert committed.call_count == (1 if mutation is None else 0)


def test_preview_failure_keeps_prepared_candidate_available_for_commit():
    robot = NS(execution_gate=NS(simulated_components={'vehicle','manipulator'}, ready=lambda: True), authorize_motion=Mock(return_value=True),
               enable_planner_output=Mock(), node=Mock())
    backend = NS(task_target_is_current=lambda *_: True)
    planner = NS(set_task_plan=Mock(side_effect=RuntimeError('display failed')))
    sampler = object()
    execution._prepare_reference(backend, robot, object(), sampler, Mock(), [0.], {},
                                 planner, ([], []), 'prepared', validate_start=Mock())
    assert robot._pending_whole_body_reference['sampler'] is sampler
    robot.enable_planner_output.assert_called_once()
    robot.node.get_logger().warning.assert_called_once()


def test_startup_release_commits_before_plant_can_move_and_waits_to_start_clock(monkeypatch):
    from simlab import reference_execution
    revision = object()
    released = []
    robot = NS(vehicle_cart_traj=NS(active=False), arm=NS(),
        _whole_body_motion=None, motion_reference_revision=0, motion_request_revision=0,
        execution_gate=NS(simulated_components={'vehicle','manipulator'}, ready=lambda: True, allows_output=lambda: False),
        authorize_motion=Mock(side_effect=lambda: released.append(True) or True),
        enable_planner_output=Mock(), node=Mock())
    backend = NS(task_target_is_current=lambda *_: True)
    def validate():
        assert not released, 'start validation must precede simulation release'
    execution._prepare_reference(backend, robot, revision, object(), Mock(), [0.], {},
        None, None, 'startup', validate_start=validate)
    assert not released
    def select_sample(selected, state):
        assert released
        selected._whole_body_motion['clock'] = 123.
        selected._whole_body_motion['previous'] = 123.
        return object()
    monkeypatch.setattr(reference_execution, '_advance_reference', select_sample)
    reference_execution.advance_reference(robot, {})
    assert robot._pending_whole_body_reference is None
    assert robot._whole_body_motion['clock'] is None
    assert robot._whole_body_motion['previous'] is None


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
