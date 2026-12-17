"""Whole-body path/derivative/dynamics validation, independent of robot execution."""
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import fcl
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from simlab.motion_planning.whole_body import (
    WholeBodyLimits, WholeBodyPlanningRequest, WholeBodyReference, ToolPositionConstraint)
from simlab.motion_planning.planners.whole_body import WholeBodyRrtConnectPlanner
from simlab.motion_planning.trajectory_generators.whole_body import WholeBodyTrajectory
from simlab.motion_planning.whole_body_model import WholeBodyModel, WholeBodyCollisionScene

ROOT = Path(__file__).resolve().parents[1]


def clear_scene():
    """Analytic empty collision world for policy/transport tests."""
    scene = Mock(time_dependent=False)
    scene.link_radii = {}
    scene.clearance_exceeds_interval = lambda *args, **kwargs: True
    return scene


def test_orientation_task_preserves_position_region_on_exact_issued_curve(physical_model):
    from simlab.motion_planning.trajectory_generators.task_curve import TaskCurveTrajectory
    model, base, description = physical_model
    start = np.r_[base.start.vehicle_pose, base.start.arm_position]
    initial_tool = np.asarray(model.tool_pose(start))
    target = initial_tool.copy()
    target[3:7] = (Rotation.from_euler('z', .15)
        *Rotation.from_quat(initial_tool[[4,5,6,3]])).as_quat()[[3,0,1,2]]
    constraint = ToolPositionConstraint(target[:3], .01)
    request = replace(base, goal_tool_pose=target, tool_position_constraint=constraint)
    scene, _ = make_scene(model, request, description)
    result = WholeBodyRrtConnectPlanner(model, scene).plan_whole_body(request)
    assert result.is_success, result.message
    from simlab.motion_planning.trajectory_generators.whole_body import trajectory_from_payload
    curve = trajectory_from_payload(result.trajectory_representation, ROOT/'resource')
    assert curve.position_constraint['radius'] == .01
    np.testing.assert_allclose(curve.configurations[0], start, atol=2e-12)
    for instant in np.linspace(0., curve.duration, 301):
        reference = curve.sample(float(instant))
        tool = model.tool_pose(np.r_[reference.vehicle_pose, reference.arm_position])
        assert constraint.contains(tool[:3])
    np.testing.assert_allclose(model.tool_pose(curve.configurations[-1])[:3], target[:3], atol=1e-10)
    assert result.metadata['motion_cost']['angular_length'] < .5


def test_constrained_direct_does_not_prepare_irrelevant_endpoints(physical_model, monkeypatch):
    from simlab.motion_planning.trajectory_generators.task_curve import (
        TaskCurveTrajectory, source_configuration)
    model, base, _ = physical_model
    start = np.r_[base.start.vehicle_pose,base.start.arm_position]
    target = np.asarray(model.tool_pose(start)).copy()
    target[3:7] = (Rotation.from_euler('z',.15)
        *Rotation.from_quat(target[[4,5,6,3]])).as_quat()[[3,0,1,2]]
    goals = []
    for change in (2.,1.,0.):
        arm = start[7:].copy()
        arm[1:3] += change
        goals.append(source_configuration(np.r_[target,arm],model.assets))
    request = replace(base,goal_tool_pose=target,time_limit=1.,
        tool_position_constraint=ToolPositionConstraint(target[:3],.01))
    monkeypatch.setattr(model,'goal_configurations',lambda _:iter(goals))
    monkeypatch.setattr(model,'effort_feasible_many',
                        lambda references,_:np.ones(len(references),dtype=bool))
    actual_timing = TaskCurveTrajectory.timed
    certified = []

    def certify(curve,*args,**kwargs):
        # The far branches have a larger metric lower bound than the complete
        # nearby solution. Preparing their timing would waste the request budget.
        np.testing.assert_array_equal(curve.task_nodes[-1,7:],start[7:])
        certified.append(curve.task_nodes.copy())
        return actual_timing(curve,*args,**kwargs)

    monkeypatch.setattr(TaskCurveTrajectory,'timed',certify)
    scene = clear_scene()
    scene.is_valid.return_value = True
    result = WholeBodyRrtConnectPlanner(model,scene).plan_whole_body(request)
    assert result.is_success,result.message
    assert len(certified) == 1
    assert result.metadata['preparation']['endpoint_expansions'] == 1
    assert result.metadata['preparation']['source_timing_certifications'] == 1
    np.testing.assert_allclose(result.arm_position[-1],start[7:])


def test_constrained_admission_rejects_incomplete_reference_batch(physical_model,monkeypatch):
    from simlab.motion_planning.trajectory_generators.task_curve import TaskCurveTrajectory
    model,base,_ = physical_model
    start = np.r_[base.start.vehicle_pose,base.start.arm_position]
    target = np.asarray(model.tool_pose(start))
    request = replace(base,goal_tool_pose=target,
        tool_position_constraint=ToolPositionConstraint(target[:3],.01))
    monkeypatch.setattr(model,'goal_configurations',lambda _:iter([start]))
    monkeypatch.setattr(TaskCurveTrajectory,'sample_many',lambda self,times:[],raising=False)
    effort = Mock(side_effect=AssertionError('Incomplete samples must not reach physics admission'))
    monkeypatch.setattr(model,'effort_feasible_many',effort)
    scene = clear_scene()
    scene.is_valid.return_value = True
    result = WholeBodyRrtConnectPlanner(model,scene).plan_whole_body(request)
    assert not result.is_success
    assert 'invalid reference sample batch' in result.message
    effort.assert_not_called()


def test_direct_goal_frontier_uses_actual_certified_cost(physical_model, monkeypatch):
    from simlab.motion_planning.trajectory_generators.task_curve import (
        TaskCurveTrajectory, source_configuration)
    model, base, _ = physical_model
    start = np.r_[base.start.vehicle_pose,base.start.arm_position]
    target = np.asarray(model.tool_pose(start)).copy()
    target[3:7] = (Rotation.from_euler('z',.15)
        *Rotation.from_quat(target[[4,5,6,3]])).as_quat()[[3,0,1,2]]
    alternative_arm = start[7:].copy()
    alternative_arm[1:3] += .5
    goals = [source_configuration(np.r_[target,arm],model.assets)
             for arm in (start[7:],alternative_arm)]
    request = replace(base,goal_tool_pose=target,
        tool_position_constraint=ToolPositionConstraint(target[:3],.01))
    monkeypatch.setattr(model,'goal_configurations',lambda _:iter(goals))
    monkeypatch.setattr(model,'effort_feasible_many',
                        lambda references,_:np.ones(len(references),dtype=bool))
    actual_timing = TaskCurveTrajectory.timed
    prepared = []

    def certify(curve,*args,**kwargs):
        prepared.append(curve.task_nodes[-1,7:].copy())
        timed = actual_timing(curve,*args,**kwargs)
        # A more conservative feasible certificate changes actual score. The
        # cheaper endpoint bound must not cause premature admission of it.
        return timed.scaled(8.) if np.array_equal(curve.task_nodes[-1,7:],start[7:]) else timed

    monkeypatch.setattr(TaskCurveTrajectory,'timed',certify)
    scene = clear_scene()
    scene.is_valid.return_value = True
    result = WholeBodyRrtConnectPlanner(model,scene).plan_whole_body(request)
    assert result.is_success,result.message
    np.testing.assert_array_equal(prepared[0],start[7:])
    np.testing.assert_allclose(result.arm_position[-1],alternative_arm)
    assert any(np.array_equal(item,alternative_arm) for item in prepared)
    assert not result.metadata['graph_search_used']
    issued = result.metadata['timing_attempts'][result.metadata['issued_timing_attempts'][0]]
    assert issued['candidate'] == 1 and issued['status'] == 'feasible'
    assert result.metadata['motion_cost']['duration'] == pytest.approx(result.time_from_start[-1])


def test_position_constrained_start_outside_region_is_not_projected(physical_model):
    model, base, _ = physical_model
    start = np.r_[base.start.vehicle_pose, base.start.arm_position]
    target = np.asarray(model.tool_pose(start)).copy()
    target[0] += .05
    request = replace(base, goal_tool_pose=target,
        tool_position_constraint=ToolPositionConstraint(target[:3], .01))
    scene = clear_scene()
    result = WholeBodyRrtConnectPlanner(model, scene).plan_whole_body(request)
    assert not result.is_success
    assert 'start tool position is outside' in result.message
    assert not result.trajectory_representation
    scene.is_valid.assert_not_called()


@pytest.mark.parametrize('blocked_by', ['collision', 'actuator', 'native_collision'])
def test_constrained_rrt_reconstruction_keeps_selected_task_curves(physical_model, monkeypatch, blocked_by):
    from simlab.motion_planning.trajectory_generators.task_curve import TaskCurveTrajectory
    model, base, _ = physical_model
    start = np.r_[base.start.vehicle_pose, base.start.arm_position]
    anchor = np.asarray(model.tool_pose(start))[:3]

    def task_node(d, c):
        configuration = start.copy()
        configuration[8:10] = [d, c]
        tool = np.asarray(model.tool_pose(configuration))
        configuration[:3] += anchor-tool[:3]
        return np.r_[model.tool_pose(configuration), configuration[7:]], configuration

    middle1, _ = task_node(.7, .7)
    middle2, _ = task_node(1.5, .7)
    final, goal = task_node(1.5, .4)
    request = replace(base, goal_tool_pose=final[:7], time_limit=8.,
        tool_position_constraint=ToolPositionConstraint(anchor, .01))
    monkeypatch.setattr(model, 'goal_configurations', lambda _: iter([goal]))
    def loaded(q):
        return .95 < q[8] < 1.2 and abs(q[9]-.4) < .1
    monkeypatch.setattr(model, 'effort_feasible_many', lambda references, _: np.array([
        not (blocked_by == 'actuator' and loaded(np.r_[r.vehicle_pose,r.arm_position]))
        for r in references],dtype=bool))
    scene = clear_scene()
    scene.is_valid.side_effect = lambda q, t=0.: not (blocked_by.endswith('collision') and loaded(q))
    if blocked_by.endswith('collision'):
        # This policy fixture owns an analytic obstacle in (d,c) coordinates,
        # not a physical mesh. Bound those coordinates directly from the source
        # curve envelope; Cartesian link reaches cannot be inverted into angles.
        frame = 'configuration_arm_coordinates'
        scene.link_radii = {frame: 0.}
        monkeypatch.setattr(model,'collision_motion_bounds',lambda envelope,h,radii:
            ({frame:np.nextafter(h*max(envelope[7:9]),np.inf)},{}))
        def interval_clear(q, displacement, self_displacements=None):
            delta = displacement[frame]
            return (q[8]+delta <= .95 or q[8]-delta >= 1.2
                    or q[9]+delta <= .3 or q[9]-delta >= .5)
        scene.clearance_exceeds_interval = interval_clear
    planner = WholeBodyRrtConnectPlanner(model, scene)
    edges = []

    def search(first, goals, bounds, valid, edge_valid, *args, **kwargs):
        assert callable(kwargs['state_sampler'])
        path = np.array([first, middle1, middle2, final])
        for a, b in zip(path[:-1], path[1:]):
            assert valid(a) and valid(b) and edge_valid(a, b)
            edges.append((a.copy(), b.copy()))
        return path

    if blocked_by != 'native_collision':
        monkeypatch.setattr(planner, '_search', search)
    result = planner.plan_whole_body(request)
    assert result.is_success, result.message
    from simlab.motion_planning.trajectory_generators.whole_body import trajectory_from_payload
    curve = trajectory_from_payload(result.trajectory_representation, ROOT/'resource')
    if blocked_by == 'native_collision':
        assert len(curve.task_nodes) >= 3
    else:
        assert len(edges) == 3
        assert 2 <= len(curve.task_nodes) <= 4
        assert result.metadata['preparation']['graph_edges_before_shortcut'] == 3
        if curve.representation_type != 'simlab.fixed_orientation_polynomial_curve.v1':
            assert result.metadata['preparation']['graph_edges_after_shortcut'] == len(curve.task_nodes)-1
    if blocked_by == 'actuator':
        assert any(item['status'] == 'infeasible' for item in result.metadata['timing_attempts'])
    for instant in np.linspace(0., curve.duration, 201):
        reference = curve.sample(float(instant))
        configuration = np.r_[reference.vehicle_pose, reference.arm_position]
        assert scene.is_valid(configuration)
        assert request.tool_position_constraint.contains(model.tool_pose(configuration)[:3])
        assert model.effort_feasible_many([reference], request.limits).all()


def test_constant_arm_boundary_tilt_yaw_is_not_falsely_rejected(physical_model, monkeypatch):
    model, base, _ = physical_model
    first = np.r_[base.start.vehicle_pose,base.start.arm_position]
    initial_rotation = Rotation.from_euler('x',base.limits.reference_vehicle_tilt)
    first[3:7] = initial_rotation.as_quat()[[3,0,1,2]]
    initial_tool = np.asarray(model.tool_pose(first))
    goal = first.copy()
    goal[3:7] = (Rotation.from_euler('z',np.pi)*initial_rotation).as_quat()[[3,0,1,2]]
    goal[:3] += initial_tool[:3]-np.asarray(model.tool_pose(goal))[:3]
    request = replace(base, start=replace(base.start,vehicle_pose=first[:7]),
        goal_tool_pose=model.tool_pose(goal),
        tool_position_constraint=ToolPositionConstraint(initial_tool[:3],.01))
    monkeypatch.setattr(model,'goal_configurations',lambda _:iter([goal]))
    monkeypatch.setattr(model,'effort_feasible_many',
                        lambda references,_:np.ones(len(references),dtype=bool))
    scene = clear_scene()
    scene.is_valid.return_value = True
    result = WholeBodyRrtConnectPlanner(model,scene).plan_whole_body(request)
    assert result.is_success,result.message
    from simlab.motion_planning.trajectory_generators.task_curve import TaskCurveTrajectory
    curve = TaskCurveTrajectory.from_payload(result.trajectory_representation,model.assets)
    for time in np.linspace(0.,curve.duration,101):
        from simlab.motion_planning.whole_body import vehicle_tilt
        assert vehicle_tilt(curve.sample(float(time)).vehicle_pose[3:7]) <= base.limits.reference_vehicle_tilt+1e-10


def test_fixed_arm_circle_cannot_cross_xyz_bound_between_collision_samples(physical_model, monkeypatch):
    from simlab.motion_planning.trajectory_generators.task_curve import TaskCurveTrajectory
    model, base, _ = physical_model
    original = np.r_[base.start.vehicle_pose,base.start.arm_position]
    lever = np.asarray(model.tool_pose(original))[:3]-original[:3]
    peak = np.arctan2(lever[1],-lever[0])
    start = original.copy()
    start[3:7] = Rotation.from_euler('z',peak-.37).as_quat()[[3,0,1,2]]
    tool = np.asarray(model.tool_pose(start))
    goal = start.copy()
    goal[3:7] = Rotation.from_euler('z',peak+.83).as_quat()[[3,0,1,2]]
    goal[:3] += tool[:3]-np.asarray(model.tool_pose(goal))[:3]
    raw = TaskCurveTrajectory.from_states(tool,start[7:],model.tool_pose(goal),goal[7:],
                                         model.assets,durations=[1.])
    bound = raw.constant_arm_position_bounds(0)[0,1]-.000001
    positions = base.limits.position_bounds.copy()
    positions[0,1] = bound
    assert start[0] < bound and goal[0] < bound
    request = replace(base,start=replace(base.start,vehicle_pose=start[:7]),
        goal_tool_pose=model.tool_pose(goal), limits=replace(base.limits,position_bounds=positions),
        tool_position_constraint=ToolPositionConstraint(tool[:3],.01))
    monkeypatch.setattr(model,'goal_configurations',lambda _:iter([goal]))
    effort = Mock(return_value=np.ones(1,dtype=bool))
    monkeypatch.setattr(model,'effort_feasible_many',effort)
    scene = clear_scene()
    scene.is_valid.return_value = True
    planner = WholeBodyRrtConnectPlanner(model,scene)
    search = Mock(side_effect=ValueError('No alternate curve in this test'))
    monkeypatch.setattr(planner,'_search',search)
    result = planner.plan_whole_body(request)
    assert not result.is_success
    search.assert_called_once()
    effort.assert_not_called()


def test_physical_retiming_is_retained_in_directed_connection(physical_model, monkeypatch):
    model, base, _ = physical_model
    start = np.r_[base.start.vehicle_pose, base.start.arm_position]
    near = start.copy()
    near[0] += .1
    monkeypatch.setattr(model, 'goal_configurations', lambda _: iter([near]))
    monkeypatch.setattr(model, 'tool_pose', lambda _: base.goal_tool_pose)
    monkeypatch.setattr(model, 'effort_batch_size', 10000)

    def effort(references, _):
        rejected = (references[-1].vehicle_pose[0] < .2
                    and max(abs(reference.body_velocity[0]) for reference in references) > .06)
        return np.full(len(references), not rejected, dtype=bool)

    monkeypatch.setattr(model, 'effort_feasible_many', effort)
    scene = clear_scene()
    scene.is_valid.return_value = True
    planner = WholeBodyRrtConnectPlanner(model, scene)
    result = planner.plan_whole_body(base)
    assert result.is_success, result.message
    np.testing.assert_allclose(result.xyz[-1], near[:3])
    attempts = result.metadata['timing_attempts']
    assert any(item['attempt'] == 0 and item['status'] == 'infeasible' for item in attempts)
    issued = [attempts[index] for index in result.metadata['issued_timing_attempts']]
    assert all(item['attempt'] == 1 and item['status'] == 'feasible' for item in issued)
    assert not result.metadata['graph_search_used']
    curve = WholeBodyTrajectory.from_payload(result.trajectory_representation)
    assert len(curve.times) == 2
    for fraction in (.2,.4,.6,.8):
        assert np.linalg.norm(curve.sample(curve.duration*fraction).body_velocity) > 0.



def test_stationary_boundary_accepts_feedback_noise_without_changing_measurements(physical_model):
    from simlab.whole_body_execution import stationary_start
    model, request, description = physical_model
    state = dict(body_vel=np.full(6, 3e-4), body_acc=np.full(6, .006),
                 q=request.start.arm_position.copy(), dq=np.full(4, 2e-4), ddq=np.full(4, .003))
    boundary = stationary_start(request.start.vehicle_pose, state)
    np.testing.assert_array_equal(state['body_vel'], np.full(6, 3e-4))
    np.testing.assert_array_equal(state['body_acc'], np.full(6, .006))
    np.testing.assert_array_equal(boundary.arm_position, state['q'])
    np.testing.assert_array_equal(np.r_[boundary.body_velocity, boundary.body_acceleration,
                                      boundary.arm_velocity, boundary.arm_acceleration], np.zeros(20))
    scene, _ = make_scene(model, request, description)
    result = WholeBodyRrtConnectPlanner(model, scene).plan_whole_body(replace(request, start=boundary))
    assert result.is_success, result.message
    for key in ('body_vel', 'dq'):
        moving = dict(state); moving[key] = state[key].copy(); moving[key][0] = .01
        with pytest.raises(ValueError, match='start is moving'):
            stationary_start(request.start.vehicle_pose, moving)
    invalid = dict(state, body_acc=np.full(6, np.nan))
    with pytest.raises(ValueError):
        stationary_start(request.start.vehicle_pose, invalid)


@pytest.mark.parametrize('interruption', [None, 'stop', 'configuration', 'space'])
def test_active_whole_body_request_holds_then_waits_and_cancels_safely(monkeypatch, interruption):
    from types import SimpleNamespace as NS
    from unittest.mock import Mock
    from simlab.robot import Robot, ControlMode
    from simlab import whole_body_execution as execution
    clock = [0.]
    monkeypatch.setattr('simlab.robot.time.monotonic', lambda: clock[0])
    monkeypatch.setattr(execution, 'ready', lambda *args: True)
    monkeypatch.setattr(execution, 'scene_revision', lambda *args: 'scene')
    dispatch = Mock(return_value=True)
    monkeypatch.setattr(execution, '_plan_from_settled_state', dispatch)
    target = {'position': [.2, .1, -1.]}
    backend = NS(scene_transition=False, get_robot_targets=lambda _: (None, None, target))
    state = dict(body_vel=np.array([.04, 0, 0, 0, 0, 0]), dq=np.zeros(4))
    robot = Robot.__new__(Robot)
    robot.node = Mock()
    robot.execution_gate = NS(simulated_components={'vehicle','manipulator'}, ready=lambda: True, allows_output=lambda: True,
                             authorized=True, startup_paused=False)
    robot._whole_body_configuration = {'planner': 'WholeBodyRRTConnect'}
    robot._motion_calculation = None
    robot.planner_action_client = Mock()
    robot.vehicle_cart_traj = NS(active=True)
    robot.hold_pose_with_feedback = Mock()
    robot.authorize_motion = Mock(return_value=True)
    robot.task_based_controller = True
    robot.control_mode = ControlMode.PLANNER
    robot.sim_reset_hold = False
    robot._replay_is_active = lambda: False
    robot.get_state = lambda: state
    assert execution.plan(backend, robot)
    robot.hold_pose_with_feedback.assert_called_once_with(preserve_attitude=True)
    assert not robot.vehicle_cart_traj.active
    tick = robot.node.create_timer.call_args.args[1]
    tick(); dispatch.assert_not_called()
    # The reported 0.00371 rad/s is compatible with the angular drift budget;
    # the same translation speed is not. A transient quiet sample is insufficient.
    state['body_vel'] = np.array([.00371, 0, 0, 0, 0, 0])
    clock[0] = 1.; tick(); dispatch.assert_not_called()
    state['body_vel'] = np.array([.0003, 0, 0, 0, .00371, 0])
    clock[0] = 2.; tick(); dispatch.assert_not_called()
    if interruption == 'stop':
        robot._cancel_planning_settle()
    elif interruption == 'configuration':
        robot._whole_body_configuration = dict(robot._whole_body_configuration)
    elif interruption == 'space':
        robot.task_based_controller = False
    target['position'][0] = 9.  # A later marker edit must not change the requested goal.
    clock[0] = 2.5; tick()
    if interruption:
        dispatch.assert_not_called()
    else:
        dispatch.assert_called_once()
        assert dispatch.call_args.args[2]['position'][0] == .2
    assert robot._planning_settle_timer is None


@pytest.fixture(scope='module')
def physical_model():
    import xacro
    from ament_index_python.packages import get_package_share_directory
    description_root = Path(get_package_share_directory('ros2_control_blue_reach_5'))
    document = xacro.parse(f'''<robot name="test" xmlns:xacro="http://www.ros.org/wiki/xacro">
      <xacro:include filename="{description_root}/xacro/urdf.xacro"/>
      <xacro:bluerov2_heavy_alpha_urdf robot_name="dory" prefix="robot_1_" attach_to_world="false"/>
      </robot>''')
    xacro.process_doc(document)
    description = document.toxml()
    names = tuple(f'robot_1__axis_{letter}' for letter in 'edcb')
    start = WholeBodyReference([0, 0, -2, 1, 0, 0, 0], np.zeros(6), np.zeros(6),
                              [3.1, .7, .4, 2.1], np.zeros(4), np.zeros(4))
    limits = WholeBodyLimits([[-3, 3], [-3, 3], [-5, 0]]+[[1, 5.5], [.01, 3.4], [.01, 3.4], [.01, 5.7]],
        [.15]*3+[.2]*3+[.3]*4, [.1]*3+[.2]*3+[.5]*4,
        tuple(f'robot_1_thruster_{i}' for i in range(1, 9))+names,
        [[-30, 30]]*8+[[-1.5, 1.5], [-1, 1], [-1, 1], [-.54, .54]], [1]*10,
        max_vehicle_tilt=np.deg2rad(10))
    request = WholeBodyPlanningRequest('robot_1_', 'world', 1, start,
        [0, 0, -2, 1, 0, 0, 0], names, limits,
        (ROOT/'resource/dynamics_profiles/dory_alpha.json').read_text(), 'scene', time_limit=5., heading_mode='free')
    import xml.etree.ElementTree as ET
    frozen = {j.get('name'): 0. for j in ET.fromstring(description).findall('joint')
              if j.get('name') not in names and j.get('type') != 'fixed' and j.find('mimic') is None}
    model = WholeBodyModel(ROOT/'resource', request, description, fixed_joint_positions=frozen)
    goal = model.tool_pose(np.r_[start.vehicle_pose, start.arm_position])
    request = replace(request, goal_tool_pose=goal+np.r_[.1, np.zeros(6)])
    model.request = request
    return model, request, description


def test_exact_sampler_derivatives_and_bounds_under_rotating_vehicle(physical_model):
    _, request, _ = physical_model
    a = np.r_[request.start.vehicle_pose, request.start.arm_position]
    b = a.copy()
    b[:3] += [.2, .1, -.2]
    b[3:7] = Rotation.from_euler('xyz', [.4, -.3, .5]).as_quat()[[3, 0, 1, 2]]
    b[7:] += [.1, .2, .1, -.2]
    trajectory = WholeBodyTrajectory.from_path([a, b], request.limits)
    assert np.max(np.abs(trajectory.sample(0).body_velocity)) == 0
    assert np.max(np.abs(trajectory.sample(trajectory.duration).arm_velocity)) < 1e-12
    for t in np.linspace(.1, trajectory.duration-.1, 21):
        h = 1e-5
        left, middle, right = [trajectory.sample(t+dt) for dt in (-h, 0, h)]
        rotation = Rotation.from_quat(middle.vehicle_pose[[4, 5, 6, 3]])
        linear = rotation.inv().apply((right.vehicle_pose[:3]-left.vehicle_pose[:3])/(2*h))*[1, -1, -1]
        angular = (Rotation.from_quat(left.vehicle_pose[[4, 5, 6, 3]]).inv()
                   * Rotation.from_quat(right.vehicle_pose[[4, 5, 6, 3]])).as_rotvec()/(2*h)*[1, -1, -1]
        np.testing.assert_allclose(middle.body_velocity, np.r_[linear, angular], atol=1e-8)
        np.testing.assert_allclose(middle.body_acceleration,
            (right.body_velocity-left.body_velocity)/(2*h), atol=1e-8)
        np.testing.assert_allclose(middle.arm_velocity,
            (right.arm_position-left.arm_position)/(2*h), atol=1e-8)
        np.testing.assert_allclose(middle.arm_acceleration,
            (right.arm_velocity-left.arm_velocity)/(2*h), atol=1e-8)
        assert np.all(np.abs(np.r_[middle.body_velocity, middle.arm_velocity]) <= request.limits.velocity_limits)
        assert np.all(np.abs(np.r_[middle.body_acceleration, middle.arm_acceleration]) <= request.limits.acceleration_limits)
        assert np.all(np.abs((right.body_acceleration-left.body_acceleration)/(2*h)) <= request.limits.jerk_limits[:6])
    restored = WholeBodyTrajectory.from_payload(json.loads(json.dumps(trajectory.as_payload())))
    np.testing.assert_array_equal(restored.sample(.5).vehicle_pose, trajectory.sample(.5).vehicle_pose)
    with pytest.raises(ValueError):
        restored.sample(restored.duration+.01)


def test_source_fk_endpoint_sampler_and_nominal_effort(physical_model):
    model, request, _ = physical_model
    model.validate_request(request)
    for goal in model.goal_configurations(request):
        actual = model.tool_pose(goal)
        np.testing.assert_allclose(actual[:3], request.goal_tool_pose[:3], atol=1e-7)
        assert (Rotation.from_quat(actual[[4, 5, 6, 3]]).inv()
                * Rotation.from_quat(request.goal_tool_pose[[4, 5, 6, 3]])).magnitude() < 1e-6
    assert model.effort_feasible(request.start, request.limits)
    impossible = replace(request.limits, effort_bounds=[[-1e-8, 1e-8]]*12).validate(4)
    assert not model.effort_feasible(request.start, impossible)
    # Independent check against the deployed computed-torque export at zero
    # tracking error/gains. Wide bounds expose its unsaturated nominal effort.
    import casadi as ca
    deployed = ca.Function.load(str(ROOT/'resource/model_functions/arm/tracking_pid.casadi'))
    for q, dq, ddq in (([3.1, .7, .4, 2.1], [0]*4, [0]*4),
                       ([2.5, .8, 1.2, 3.], [.1, -.1, .2, -.2], [.2]*4)):
        source = np.asarray(model.arm_inverse(q, dq, ddq, model.nominal.arm_baseline)).ravel()
        current = deployed(np.r_[q, 0], np.r_[dq, 0], np.r_[q, 0], np.r_[dq, 0],
            np.r_[ddq, 0], [0]*5, [0]*5, [0]*5, [0]*5, .01,
            [1e6]*5, [-1e6]*5, model.nominal.arm_baseline, model.nominal.gripper_parameters)[0]
        np.testing.assert_allclose(source, np.asarray(current).ravel()[:4], atol=1e-10)


def test_source_goal_allocation_uses_arm_and_respects_hard_tilt(physical_model):
    from simlab.motion_planning.whole_body import vehicle_tilt
    model, request, _ = physical_model
    witness = np.r_[request.start.vehicle_pose, request.start.arm_position].copy()
    witness[8:] += [.3, .1, .2]
    target = model.tool_pose(witness)
    bounded = replace(request, goal_tool_pose=target)
    candidates = list(model.goal_configurations(bounded))
    assert candidates
    for q in candidates:
        assert vehicle_tilt(q[3:7]) <= bounded.limits.max_vehicle_tilt+1e-8
        assert np.linalg.norm(q[7:]-request.start.arm_position) > .1
        np.testing.assert_allclose(model.tool_pose(q)[:3], target[:3], atol=1e-7)


def test_tilt_constraint_checks_the_geodesic_interior():
    from simlab.motion_planning.planners.whole_body import edge_within_tilt, interpolate_configuration
    from simlab.motion_planning.whole_body import vehicle_tilt
    c, s = np.cos(np.deg2rad(9)/2), np.sin(np.deg2rad(9)/2)
    a = np.r_[np.zeros(3), c, 0., s, 0., np.zeros(4)]
    b = np.r_[np.zeros(3), 0., 0., s, c, np.zeros(4)]
    assert vehicle_tilt(a[3:7]) < np.deg2rad(10)
    assert vehicle_tilt(b[3:7]) < np.deg2rad(10)
    assert vehicle_tilt(interpolate_configuration(a,b,.5)[3:7]) > np.deg2rad(10)
    assert not edge_within_tilt(a,b,np.deg2rad(10))
    assert edge_within_tilt(a,b,np.deg2rad(15))


def make_scene(model, request, description):
    from simlab.utils.meshes import collect_env_meshes
    from simlab.fcl_checker import FCLWorld
    world = FCLWorld.__new__(FCLWorld)
    world.env_xyz_bounds = (-3, 3, -3, 3, -5, 0)
    world.bodies_robot = world._build_fcl_bodies(collect_env_meshes(description)[0], 'robot')
    world.bodies_env = []
    world.bodies_dynamic = []
    return WholeBodyCollisionScene(model, world, request.scene_revision), world


def test_engine_returns_display_samples_outside_diagnostic_metadata(physical_model):
    from time import monotonic
    from simlab.planning_engine import PlanningEngine
    model, request, description = physical_model
    _, world = make_scene(model, request, description)
    engine = PlanningEngine(str(ROOT/'resource'), description, world)
    auxiliary = {name: transform for name, _, _, transform in model.joints
                 if name not in request.joint_names}
    payload = engine.plan_whole_body(dict(request=request.as_payload(),
        environment={}, obstacles=[], auxiliary=auxiliary), monotonic()+5.)
    assert 'display_paths' not in payload['metadata']
    paths = payload['display_paths']
    vehicle, tool = np.asarray(paths['vehicle']), np.asarray(paths['tool'])
    assert vehicle.shape == tool.shape and vehicle.shape[1] == 3
    sampler = WholeBodyTrajectory.from_payload(payload['trajectory_representation'])
    np.testing.assert_allclose(vehicle[[0, -1]], sampler.configurations[[0, -1], :3])
    for index in (0, -1):
        np.testing.assert_allclose(tool[index], model.tool_pose(sampler.configurations[index])[:3])


def test_full_robot_collision_and_detached_objects(physical_model):
    model, request, description = physical_model
    scene, world = make_scene(model, request, description)
    q = np.r_[request.start.vehicle_pose, request.start.arm_position]
    assert scene.is_valid(q), scene.last_collision
    before = [b['fcl_obj'].getTranslation().copy() for b in world.bodies_robot]
    moved = q.copy()
    moved[0] += 1
    assert scene.is_valid(moved), scene.last_collision
    for body, original in zip(world.bodies_robot, before):
        np.testing.assert_array_equal(body['fcl_obj'].getTranslation(), original)
    near_floor = q.copy(); near_floor[2] = -4.99
    assert not scene.is_valid(near_floor)
    assert scene.last_collision[1] == 'floor'
    # Place a small object at the distal arm link, away from the base origin.
    frames, _, _ = model.link_transforms(q)
    center = frames[model.joint_children[request.joint_names[-1]]][:3, 3]
    geom = fcl.Sphere(.04)
    world.bodies_env=[dict(geom=geom,fcl_obj=fcl.CollisionObject(geom,fcl.Transform(center)))]
    scene=WholeBodyCollisionScene(model,world,request.scene_revision)
    assert not scene.is_valid(q)
    assert scene.last_collision[1] == 'environment'


@pytest.mark.parametrize('known_bounds', [True, False])
def test_stationary_environment_broad_phase_matches_full_fcl(physical_model, known_bounds):
    model, request, description = physical_model
    _, world = make_scene(model, request, description)
    geometry = fcl.Box(.12, .18, .2)
    rotation = Rotation.from_euler('xyz', [.2, -.3, .4]).as_matrix()
    source = fcl.CollisionObject(geometry, fcl.Transform(rotation, [.65, 0., -2.]))
    body = dict(geom=geometry, fcl_obj=source)
    if known_bounds:
        body['local_bounds'] = np.array([[-.06, -.09, -.1], [.06, .09, .1]])
    world.bodies_env = [body]
    scene = WholeBodyCollisionScene(model, world, request.scene_revision, margin=.02)
    # The snapshot, including its broad-phase boxes, must be detached from
    # source-world updates while this captured request is evaluated.
    source.setTranslation(np.array([10., 10., 10.]))
    if known_bounds:
        body['local_bounds'][:]=1000.
    assert isinstance(scene.obstacles,tuple)
    results = []
    for x in np.linspace(-.8, 1.4, 31):
        q = np.r_[request.start.vehicle_pose, request.start.arm_position]
        q[0] = x
        actual = scene.is_valid(q)
        expected = True
        for _, obj in scene.robot:
            obstacle = scene.obstacles[0]
            if (fcl.collide(obj, obstacle, fcl.CollisionRequest(), fcl.CollisionResult())
                    or fcl.distance(obj, obstacle, fcl.DistanceRequest(), fcl.DistanceResult()) <= scene.margin):
                expected = False
                break
        if expected:
            expected = not any(fcl.collide(scene.robot[i][1], scene.robot[j][1],
                fcl.CollisionRequest(), fcl.CollisionResult()) for i, j in scene.self_pairs)
        assert actual == expected
        results.append(actual)
    assert any(results) and not all(results)


def test_whole_body_plan_uses_real_models_and_preserves_source_path(physical_model):
    model, request, description = physical_model
    scene, _ = make_scene(model, request, description)
    result = WholeBodyRrtConnectPlanner(model, scene).plan_whole_body(request)
    assert result.is_success, result.message
    restored = WholeBodyTrajectory.from_payload(result.as_whole_body_payload()['trajectory_representation'])
    final = restored.sample(restored.duration)
    np.testing.assert_allclose(model.tool_pose(np.r_[final.vehicle_pose, final.arm_position])[:3],
                               request.goal_tool_pose[:3], atol=1e-7)
    assert result.metadata['dynamics_samples'] > 2
    assert not result.can_transport_over_plan_vehicle_action
    assert all(scene.is_valid(np.r_[r.vehicle_pose, r.arm_position])
               for r in (restored.sample(t) for t in np.linspace(0., restored.duration, 31)))
    print('Whole-body direct plan seconds:', result.metadata['elapsed_seconds'])


def test_route_effort_rejection_retains_valid_goal_and_reports_selected_source(physical_model, monkeypatch):
    model, request, description = physical_model
    solve_goals = model.goal_configurations
    candidates = list(model.goal_configurations(request))
    first, alternative = candidates[0], candidates[2]
    original_effort_many = model.effort_feasible_many

    def effort_many(references, limits):
        # A configuration-dependent static load on the first connecting path
        # cannot be removed by slowing it down. The other branch avoids it.
        loaded = np.array([.02 < reference.vehicle_pose[0] < .08
            and abs(reference.arm_position[0]-request.start.arm_position[0]) < .005
            for reference in references])
        return original_effort_many(references, limits) & ~loaded

    monkeypatch.setattr(model, 'effort_feasible_many', effort_many)
    def selected_goals(current_request):
        # Invoke the current request's solve so candidate diagnostics have the
        # same owner as the endpoints; a prior request's report is not evidence.
        list(solve_goals(current_request))
        return iter([first, alternative])
    monkeypatch.setattr(model, 'goal_configurations', selected_goals)
    scene, _ = make_scene(model, request, description)
    result = WholeBodyRrtConnectPlanner(model, scene).plan_whole_body(request)
    assert result.is_success, result.message
    trajectory = WholeBodyTrajectory.from_payload(result.trajectory_representation)
    assert any(np.allclose(trajectory.configurations[-1],goal,atol=1e-7)
               for goal in (first,alternative))
    assert any('actuator-feasible timing' in item['reason'] for item in result.metadata['endpoint_rejections'])
    selected = result.metadata['selected_endpoint_candidate']
    assert selected is not None
    np.testing.assert_allclose(selected['configuration'],trajectory.configurations[-1],atol=1e-6)
    assert result.metadata['endpoint_ik']['selected_candidate_id'] == selected['candidate_id']
    # A failed timed route leaves its goal available while a cheaper direct
    # alternative can be admitted without introducing graph subdivision stops.
    assert len(trajectory.times) >= 2
    attempts = result.metadata['timing_attempts']
    assert any(item['status']=='infeasible' for item in attempts)
    assert all(attempts[index]['status'] == 'feasible'
               for index in result.metadata['issued_timing_attempts'])
    assert result.metadata['motion_cost']['duration']==pytest.approx(trajectory.duration)


def test_travel_heading_compares_short_reverse_motion_with_full_turns(physical_model, monkeypatch):
    model, request, _ = physical_model
    start = np.r_[request.start.vehicle_pose, request.start.arm_position]
    backward = start.copy(); backward[0] -= .7
    forward = backward.copy()
    forward[3:7] = Rotation.from_euler('z', np.pi).as_quat()[[3, 0, 1, 2]]
    task = replace(request, heading_mode='path_heading')
    # Isolate connection ranking from source IK's endpoint-ordering objective.
    monkeypatch.setattr(model, 'goal_configurations', lambda _: iter([backward, forward]))
    monkeypatch.setattr(model, 'tool_pose', lambda _: task.goal_tool_pose)
    monkeypatch.setattr(model, 'effort_feasible_many', lambda references, _: np.ones(len(references), dtype=bool))
    checked = []
    scene = clear_scene()
    scene.is_valid.side_effect = lambda q, t=0.: checked.append(q.copy()) or True
    result = WholeBodyRrtConnectPlanner(model, scene).plan_whole_body(task)
    assert result.is_success, result.message
    trajectory = WholeBodyTrajectory.from_payload(result.trajectory_representation)
    np.testing.assert_allclose(trajectory.configurations[-1], backward)
    assert len(trajectory.configurations) == 2
    # A short reverse correction is allowed when rotating away and back adds
    # substantially more motion. Candidate endpoints are checked independently;
    # the issued path itself keeps its original attitude throughout travel.
    np.testing.assert_array_equal(trajectory.configurations[:,3:7],np.tile(start[3:7],(2,1)))
    for t in np.linspace(0., trajectory.duration, 101):
        sample = trajectory.sample(t)
        assert sample.body_velocity[0] <= 1e-10


def test_soft_heading_keeps_clear_direct_motion_when_departure_turn_collides(physical_model, monkeypatch):
    model, request, _ = physical_model
    start = np.r_[request.start.vehicle_pose, request.start.arm_position]
    goal = start.copy(); goal[0] -= .7
    task = replace(request, heading_mode='path_heading')
    monkeypatch.setattr(model, 'goal_configurations', lambda _: iter([goal]))
    monkeypatch.setattr(model, 'tool_pose', lambda _: task.goal_tool_pose)
    scene = clear_scene()
    # Turning at departure hits an obstacle; the economical direct connection
    # remains available and does not require a native detour.
    def valid(q, t=0.):
        return not (np.linalg.norm(q[:3]-start[:3]) < 1e-12
                    and abs(np.dot(q[3:7], start[3:7])) < .9)
    scene.is_valid.side_effect = valid
    scene.link_radii = {model.root: 1.}
    def interval_clear(q, displacement, self_displacements=None):
        radius = displacement[model.root]
        angle = (Rotation.from_quat(start[[4,5,6,3]]).inv()
                 *Rotation.from_quat(q[[4,5,6,3]])).magnitude()
        return (angle+radius <= 2*np.arccos(.9)
                or np.linalg.norm(q[:3]-start[:3]) > radius+1e-12)
    scene.clearance_exceeds_interval = interval_clear
    planner = WholeBodyRrtConnectPlanner(model, scene)
    result = planner.plan_whole_body(task)
    assert result.is_success, result.message
    assert len(result.trajectory_representation['configurations']) == 2


def test_source_whole_body_heading_plan_checks_complete_turn_and_transit_motion(physical_model):
    model, request, description = physical_model
    target = request.goal_tool_pose.copy(); target[0] -= .7
    task = replace(request, goal_tool_pose=target, heading_mode='path_heading')
    scene, _ = make_scene(model, task, description)
    result = WholeBodyRrtConnectPlanner(model, scene).plan_whole_body(task)
    assert result.is_success, result.message
    curve = WholeBodyTrajectory.from_payload(result.trajectory_representation)
    assert result.metadata['heading_mode'] == 'path_heading'
    for t in np.linspace(0., curve.duration, 101):
        sample = curve.sample(t)
        assert scene.is_valid(np.r_[sample.vehicle_pose, sample.arm_position])
        assert model.effort_feasible(sample, task.limits)
        assert np.isfinite(sample.body_velocity).all()


def test_batched_effort_checks_match_independent_source_export_calls(physical_model):
    from simlab.utils.frames import PoseX
    model, request, _ = physical_model
    rng = np.random.default_rng(6513)
    references = [request.start]
    for _ in range(130):
        rotation = Rotation.from_euler('xyz', rng.uniform(-.4, .4, 3)).as_quat()[[3, 0, 1, 2]]
        references.append(WholeBodyReference(np.r_[rng.uniform([-2, -2, -7], [2, 2, -1]), rotation],
            rng.uniform(-.3, .3, 6), rng.uniform(-.5, .5, 6),
            rng.uniform(request.limits.position_bounds[3:, 0], request.limits.position_bounds[3:, 1]),
            rng.uniform(-.3, .3, 4), rng.uniform(-.5, .5, 4)))
    expected = []
    for reference in references:
        xyz, rpy = PoseX.from_pose(xyz=reference.vehicle_pose[:3], rot=reference.vehicle_pose[3:],
            rot_rep='quat_wxyz', frame='NWU').get_pose(frame='NED', rot_rep='euler_xyz')
        wrench = np.asarray(model.vehicle_inverse(np.r_[xyz, rpy], reference.body_velocity,
            reference.body_acceleration, model.nominal.vehicle_baseline, model.nominal.current_velocity)).ravel()
        arm = np.asarray(model.arm_inverse(reference.arm_position, reference.arm_velocity,
            reference.arm_acceleration, model.nominal.arm_baseline)).ravel()
        effort = np.r_[model.allocator@wrench, arm]
        expected.append(np.all(effort >= request.limits.effort_bounds[:, 0])
                        and np.all(effort <= request.limits.effort_bounds[:, 1]))
    size = model.effort_batch_size
    actual = np.concatenate([model.effort_feasible_many(references[i:i+size], request.limits)
                             for i in range(0, len(references), size)])
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal([model.effort_feasible(r, request.limits) for r in references], expected)
    assert actual.any() and not actual.all()


@pytest.mark.parametrize('alternative_available', [True, False], ids=['other-endpoint', 'slower-timing'])
def test_logged_timing_failure_searches_paths_and_durations(physical_model, monkeypatch, alternative_available):
    model, base, description = physical_model
    start = WholeBodyReference([7.79281640310211, .3856752944608557, -3.8565135277501557,
        .9995575293150947, .00009243789821596966, -.00004357747175420812, .02974449773896882],
        np.zeros(6), np.zeros(6), [3.1363604666082456, 1.5099599220399744, 2.7566274637948367, 2.1],
        np.zeros(4), np.zeros(4))
    endpoints = np.array([
        [5.468459100755183, .24619008828382274, -3.2160978060197154, .9995568815534278,
         .000004048647512872734, -.00007917697921163089, .029766327516193805,
         3.1412207396589404, .010000000144887883, 1.2571301648623456, 2.0968207333906865],
        [5.36005356156644, .23961575389956608, -3.0572245550965222, .9995512956770388,
         .000000000015709022624377237, -.0000000000326921045031188, .029953419009404524,
         3.141592653981655, 1.394793331976825, 2.642082022699364, 2.0968199585749043]])
    limits = replace(base.limits, position_bounds=np.array([[-23, 23], [-15, 15], [-8, 0]]
        + base.limits.position_bounds[3:].tolist()))
    request = replace(base, start=start, limits=limits, time_limit=4., base_align_weight=1.,
        goal_tool_pose=[5.889307975769043, .27136462926864624, -3.2741189002990723,
                       -.016784673742511077, .8113612026396224, .02530008582468721, .5837560956733612])
    monkeypatch.setattr(model, 'request', request)
    monkeypatch.setattr(model, 'goal_configurations', lambda _: iter(endpoints[:2 if alternative_available else 1]))
    _, world = make_scene(model, request, description)
    world.env_xyz_bounds = tuple(limits.position_bounds[:3].ravel())
    scene = WholeBodyCollisionScene(model, world, request.scene_revision)
    result = WholeBodyRrtConnectPlanner(model, scene).plan_whole_body(request)
    assert result.is_success, result.message
    attempts = result.metadata['timing_attempts']
    issued = [attempts[index] for index in result.metadata['issued_timing_attempts']]
    assert all(item['status'] == 'feasible' for item in issued)
    trajectory = WholeBodyTrajectory.from_payload(result.trajectory_representation)
    if alternative_available:
        # The better complete-motion score can select the feasible branch before
        # spending validation on the lower endpoint-only displacement score.
        assert [item['attempt'] for item in issued] == [0]
        np.testing.assert_allclose(trajectory.configurations[-1], endpoints[1])
        assert trajectory.duration == pytest.approx(32.0608096715943)
    else:
        assert attempts[0]['status'] == 'infeasible'
        assert any(item['attempt']>0 and item['status']=='feasible' for item in attempts)
        np.testing.assert_allclose(trajectory.configurations[-1], endpoints[0])
        assert not result.metadata['graph_search_used']
        assert len(trajectory.times)==2
        assert np.linalg.norm(trajectory.sample(trajectory.duration/2).body_velocity)>0.
        assert result.metadata['motion_cost']['duration']==pytest.approx(trajectory.duration)


def test_failures_do_not_produce_executable_references(physical_model):
    model, request, description = physical_model
    scene, _ = make_scene(model, request, description)
    planner = WholeBodyRrtConnectPlanner(model, scene)
    moving = replace(request, start=replace(request.start, arm_velocity=[.1]*4))
    assert 'settled' in planner.plan_whole_body(moving).message
    assert not planner.plan_whole_body(request, termination_requested=lambda: True).is_success
    assert not planner.plan_whole_body(replace(request, time_limit=1e-9)).is_success
    assert not planner.plan_whole_body(replace(request, scene_revision='changed')).is_success


@pytest.mark.parametrize('heading_mode', ['free', 'path_heading'])
def test_native_rrt_connect_detours_around_obstacle(heading_mode):
    # Exercise the actual native search, rather than only its direct-edge fast path.
    start = np.array([-1., 0, -2, 1, 0, 0, 0, .5])
    goal = start.copy(); goal[0] = 1.
    def valid(q):
        return not (abs(q[0]) < .3 and abs(q[1]) < .5)
    def edge(a, b):
        return all(valid(a+(b-a)*s) for s in np.linspace(0, 1, 101))
    from simlab.motion_planning.heading import heading_connection, compile_heading_path
    def connection(a, b):
        expanded = heading_connection(a, b, heading_mode, horizontal_resolution_m=.01)
        return all(edge(first, second) for first, second in zip(expanded[:-1], expanded[1:]))
    from time import monotonic
    path = WholeBodyRrtConnectPlanner._search(start, [goal],
        np.array([[-2, 2], [-2, 2], [-3, -1], [0, 1]]), valid, connection,
        monotonic()+3., lambda: False, velocity_limits=np.ones(7), motion_weights=np.ones(4),
        max_vehicle_tilt=np.deg2rad(10))
    np.testing.assert_allclose(path[0], start)
    np.testing.assert_allclose(path[-1], goal)
    expanded = compile_heading_path(path, heading_mode, horizontal_resolution_m=.01)
    assert all(edge(a, b) for a, b in zip(expanded[:-1], expanded[1:]))
    if heading_mode == 'path_heading':
        for a, b in zip(expanded[:-1], expanded[1:]):
            direction = b[:2]-a[:2]
            if np.linalg.norm(direction) > .01:
                forward = Rotation.from_quat(a[[4, 5, 6, 3]]).apply([1., 0., 0.])
                assert np.dot(forward[:2], direction) > 0.


@pytest.mark.parametrize('horizontal,tolerance', [
    (.000246, .01), (.010001, .01), (.000246, .0001),
])
def test_pose_precision_does_not_force_near_goal_heading_turns(
        physical_model, monkeypatch, horizontal, tolerance):
    model, base, description = physical_model
    start = np.r_[base.start.vehicle_pose, base.start.arm_position]
    goal = start.copy()
    goal[:3] += [-horizontal, 0., -.3995]
    request = replace(base, goal_tool_pose=model.tool_pose(goal),
        heading_mode='path_heading', position_tolerance=tolerance)
    monkeypatch.setattr(model, 'request', request)
    monkeypatch.setattr(model, 'goal_configurations', lambda _: iter([goal]))
    scene, _ = make_scene(model, request, description)
    result = WholeBodyRrtConnectPlanner(model, scene).plan_whole_body(request)
    assert result.is_success, result.message
    trajectory = WholeBodyTrajectory.from_payload(result.trajectory_representation)
    assert len(trajectory.configurations) == 2
    assert result.metadata['heading_horizontal_resolution_m'] == tolerance
    np.testing.assert_allclose(trajectory.configurations[-1], goal, atol=1e-12)
    assert trajectory.duration < 6.
    for t in np.linspace(0., trajectory.duration, 31):
        np.testing.assert_allclose(trajectory.sample(t).body_velocity[3:], 0., atol=1e-12)


def test_execution_samples_all_references_on_one_clock_and_rejects_clock_reset(physical_model):
    from types import SimpleNamespace
    from simlab.reference_execution import advance_reference as sample
    from simlab.motion_execution import MotionExecutionServer
    _, request, _ = physical_model
    a = np.r_[request.start.vehicle_pose, request.start.arm_position]
    b = a.copy(); b[0] += .1; b[7] += .1
    trajectory = WholeBodyTrajectory([a, b], [2.])
    ticks = iter([10., 11., 12., 13., 11.])
    motion = dict(sampler=trajectory, clock=None, previous=None, guard=lambda: None,
                  grasper=np.array([0.]), finished=False)
    robot = SimpleNamespace(_whole_body_motion=motion,
        world_nwu_to_map_ned=lambda p, q: (p, np.zeros(3)), normalize_angle=lambda a, b: a,
        pose_command=[0.]*6, arm=SimpleNamespace(),
        planner_action_client=SimpleNamespace(busy=False), _planning_settle_timer=None,
        _motion_calculation=None, execution_gate=SimpleNamespace(releasing=False))
    def execution_now():
        value = next(ticks)
        robot._control_ros_stamp_ns = int(value*1e9)
        return value
    robot._execution_now = execution_now
    sample(robot, {'grasper_q': [.0004]})  # Normal startup feedback quantization.
    assert MotionExecutionServer.pending(robot)
    sample(robot, {'grasper_q': [.0004]})
    reference = trajectory.sample(1.)
    np.testing.assert_array_equal(robot.pose_command[:3], reference.vehicle_pose[:3])
    np.testing.assert_array_equal(robot.body_vel_command, reference.body_velocity)
    np.testing.assert_array_equal(robot.body_acc_command, reference.body_acceleration)
    np.testing.assert_array_equal(robot.arm.q_command, reference.arm_position)
    np.testing.assert_array_equal(robot.arm.dq_command, reference.arm_velocity)
    np.testing.assert_array_equal(robot.arm.ddq_command, reference.arm_acceleration)
    np.testing.assert_array_equal(motion['reference'].vehicle_pose, reference.vehicle_pose)
    assert motion['sample_stamp'].sec == 11 and motion['sample_stamp'].nanosec == 0
    sample(robot, {'grasper_q': [.0004]})
    assert motion['finished'] and not MotionExecutionServer.pending(robot)
    from unittest.mock import patch
    final_reference = motion['reference']
    with patch.object(trajectory, 'sample', side_effect=AssertionError('resampled a final hold')):
        sample(robot, {'grasper_q': [.0004]})
    assert motion['reference'] is final_reference and motion['sample_stamp'].sec == 13
    with pytest.raises(ValueError, match='backwards'):
        sample(robot, {'grasper_q': [.0004]})
    # A new accepted motion owns a new clock and must never reuse the old end.
    robot._whole_body_motion = dict(sampler=trajectory, clock=None, previous=None,
        guard=lambda: None, grasper=np.array([0.]), finished=False)
    robot._execution_now = lambda: 20.
    robot._control_ros_stamp_ns = 20_000_000_000
    sample(robot, {'grasper_q': [.0004]})
    np.testing.assert_array_equal(robot._whole_body_motion['reference'].vehicle_pose, a[:7])


def test_scene_guard_rejects_before_replacing_any_reference(physical_model):
    from types import SimpleNamespace
    from simlab.reference_execution import advance_reference as sample
    def invalid_scene():
        raise ValueError('Scene changed')
    robot = SimpleNamespace(_whole_body_motion={'guard': invalid_scene}, pose_command=[42.]*6)
    with pytest.raises(ValueError, match='Scene changed'):
        sample(robot, {})
    assert robot.pose_command == [42.]*6


def test_named_menu_configuration_uses_installed_profile_and_live_limits(monkeypatch):
    from types import SimpleNamespace as NS
    from unittest.mock import Mock
    from simlab import whole_body_execution as execution
    from simlab.dynamics_profiles import load_robot_dynamics_profile
    from simlab.uvms_backend import UVMSBackendCore as Backend
    monkeypatch.setattr(execution,'get_package_share_directory',lambda _:str(ROOT/'resource'))
    backend=Backend.__new__(Backend)
    backend.urdf_string='<robot name="test"/>'
    backend.fcl_world=NS(env_xyz_bounds=(-7,12,-3,5,-8,0))
    backend._notify_state_changed=Mock()
    robot=NS(prefix='robot_9_',planner_name='Bitstar',task_based_controller=True,
        active_model_profile=load_robot_dynamics_profile('dory_alpha_payload_0p38kg'),
        arm=NS(joints=[f'robot_9__axis_{a}' for a in 'edcb']),
        ik_joint_lower=np.array([1,.01,.01,.01]),ik_joint_upper=np.array([5.5,3.4,3.4,5.7]),
        ik_joint_velocity=np.array([.2,.5,.1,.4]),_motion_calculation=None,
        execution_gate=NS(simulated_components={'vehicle','manipulator'}),
        planning_client=Mock(), node=Mock())
    robot.planning_client.ready.return_value = False
    ok,message=backend.set_robot_task_planner(robot,'WholeBodyRRTConnect')
    assert ok,message
    config=robot._whole_body_configuration
    assert config['model_profile']['manipulator']['payload_mass']==pytest.approx(.38)
    np.testing.assert_array_equal(config['limits']['position_bounds'][:3],[[-7,12],[-3,5],[-8,0]])
    np.testing.assert_array_equal(config['limits']['velocity_limits'][6:],[.2,.36,.1,.36])
    assert config['collision_validation'] == 'sampled'
    assert config['limits']['vehicle_tilt_tracking_margin']==pytest.approx(.01)
    assert config['limits']['actuator_names'][-4:]==robot.arm.joints
    assert config['limits']['actuator_names'][0]=='robot_9_thruster_1'
    assert robot.planner_name=='Bitstar'
    assert backend.task_planner_status(robot)==dict(name='WholeBodyRRTConnect',ready=False,preparing=False)
    robot.planning_client.ready.return_value = True
    assert backend.task_planner_status(robot)['ready']
    backend._notify_state_changed.assert_called_once_with(robot)
    robot.task_based_controller=False
    assert not backend.set_robot_task_planner(robot,'WholeBodyRRTConnect')[0]
    robot.task_based_controller=True
    robot.execution_gate.simulated_components={'vehicle'}
    assert not backend.set_robot_task_planner(robot,'WholeBodyRRTConnect')[0]


def test_tilt_tracking_margin_reserves_clearance_and_checks_logged_start_recovery(physical_model):
    from simlab.motion_planning.whole_body import vehicle_tilt
    model, request, description = physical_model
    limits = replace(request.limits, vehicle_tilt_tracking_margin=.01).validate(4)
    # A settled measured start inside the outer bound must not be rejected
    # merely because its reference must now return into the inner cone.
    attitude = Rotation.from_euler('y', np.deg2rad(9.8)).as_quat()[[3,0,1,2]]
    start = replace(request.start, vehicle_pose=np.r_[request.start.vehicle_pose[:3], attitude])
    bounded = replace(request, start=start, limits=limits)
    candidates = list(model.goal_configurations(bounded))
    assert candidates
    assert all(vehicle_tilt(q[3:7]) <= limits.reference_vehicle_tilt+1e-8 for q in candidates)
    scene, _ = make_scene(model, bounded, description)
    result = WholeBodyRrtConnectPlanner(model, scene).plan_whole_body(bounded)
    assert result.is_success, result.message
    curve = WholeBodyTrajectory.from_payload(result.trajectory_representation)
    tilts = [vehicle_tilt(curve.sample(t).vehicle_pose[3:]) for t in np.linspace(0.,curve.duration,301)]
    assert max(tilts) <= np.deg2rad(9.8)+1e-8
    assert tilts[-1] <= limits.reference_vehicle_tilt+1e-8
    # The logged 10.028-degree state is kept exactly as measured. Only a
    # fully checked return is executable; the operating cone is not a collider.
    quaternion = Rotation.from_euler('y', np.deg2rad(10.02835)).as_quat()[[3,0,1,2]]
    outside = replace(start, vehicle_pose=np.r_[start.vehicle_pose[:3], quaternion])
    recovery = replace(bounded, start=outside)
    recovered = WholeBodyRrtConnectPlanner(model, scene).plan_whole_body(recovery)
    assert recovered.is_success, recovered.message
    assert recovered.metadata['tilt_recovery']
    curve = WholeBodyTrajectory.from_payload(recovered.trajectory_representation)
    np.testing.assert_allclose(curve.sample(0).vehicle_pose, outside.vehicle_pose, atol=1e-12)
    tilts = [vehicle_tilt(curve.sample(t).vehicle_pose[3:]) for t in np.linspace(0.,curve.duration,301)]
    assert max(tilts) <= np.deg2rad(10.02835)+1e-8
    assert tilts[-1] <= limits.reference_vehicle_tilt+1e-8
    # No margin means no recovery allowance, and larger deviations still fail.
    with pytest.raises(ValueError, match='admitted tilt recovery region'):
        replace(request, start=outside)
    far = replace(outside, vehicle_pose=np.r_[outside.vehicle_pose[:3],
        Rotation.from_euler('y', np.deg2rad(11.)).as_quat()[[3,0,1,2]]])
    with pytest.raises(ValueError, match='admitted tilt recovery region'):
        replace(recovery, start=far)
    bad_joint = outside.arm_position.copy(); bad_joint[0] = limits.position_bounds[3,1]+.01
    with pytest.raises(ValueError, match='Start configuration is outside'):
        replace(recovery, start=replace(outside, arm_position=bad_joint))
    # Admission of a tilt deviation must never bypass collision checking.
    scene.is_valid = lambda q, t=0.: False
    blocked = WholeBodyRrtConnectPlanner(model, scene).plan_whole_body(recovery)
    assert not blocked.is_success and 'collision' in blocked.message


def test_replan_supersedes_finished_region_before_settled_capture(monkeypatch):
    from types import SimpleNamespace as NS
    from unittest.mock import Mock
    from simlab.robot import Robot, ControlMode
    from simlab import whole_body_execution as execution
    clock = [0.]
    monkeypatch.setattr('simlab.robot.time.monotonic', lambda: clock[0])
    monkeypatch.setattr(execution, 'ready', lambda *args: True)
    monkeypatch.setattr(execution, 'scene_revision', lambda *args: 'scene')
    dispatch = Mock(return_value=True)
    monkeypatch.setattr(execution, '_plan_from_settled_state', dispatch)
    robot = Robot.__new__(Robot)
    robot.node = Mock()
    robot.execution_gate = NS(simulated_components={'vehicle','manipulator'}, ready=lambda: True, allows_output=lambda: True,
                             authorized=True, startup_paused=False)
    robot._whole_body_configuration = {'planner': 'WholeBodyRRTConnect'}
    robot._motion_calculation = None
    robot.planner_action_client = Mock()
    robot.vehicle_cart_traj = NS(active=False)
    robot.hold_pose_with_feedback = Mock()
    robot.authorize_motion = Mock(return_value=True)
    robot.task_based_controller = True
    robot.control_mode = ControlMode.PLANNER
    robot.sim_reset_hold = False
    robot._replay_is_active = lambda: False
    previous = dict(finished=True, guard=Mock(side_effect=ValueError('obsolete old region')))
    robot._whole_body_motion = previous
    robot.pose_command = [0.,0.,-2.,0.,0.,0.]
    robot.arm = NS(q_command=[3.1,.7,.4,2.1])
    measured = dict(body_vel=np.zeros(6), dq=np.zeros(4),
                    pose=[0.,0.,-2.,.001,0.,0.], q=[3.1,.701,.4,2.1])
    robot.get_state = lambda: measured
    def hold_feedback(*, preserve_attitude):
        assert preserve_attitude
        robot._whole_body_motion = None
        robot.pose_command = list(measured['pose'])
        robot.arm.q_command = list(measured['q'])
    robot.hold_pose_with_feedback.side_effect = hold_feedback
    target = {'position': [.2,.1,-1.]}
    backend = NS(scene_transition=False, get_robot_targets=lambda _: (None,None,target))
    assert execution.plan(backend, robot)
    robot.hold_pose_with_feedback.assert_called_once_with(preserve_attitude=True)
    previous['guard'].assert_not_called()
    assert robot._whole_body_motion is None
    assert robot.pose_command[3] == .001 and robot.arm.q_command[1] == .701
    tick = robot.node.create_timer.call_args.args[1]
    tick(); dispatch.assert_not_called()
    clock[0] = .5; tick()
    dispatch.assert_called_once()
    assert robot._whole_body_motion is None  # feedback hold until complete plan admission
    assert dispatch.call_args.args[2] == target
    assert target == {'position': [.2,.1,-1.]}  # no measured-point target rewrite


@pytest.mark.parametrize('exact_horizontal', [False, True], ids=['logged_goal','horizontal_axis'])
def test_whole_body_endpoint_uses_the_same_posture_policy_as_endpoint_ik(physical_model, exact_horizontal):
    from simlab.motion_planning.kinematics.inverse.whole_body import EndpointIK
    from test_endpoint_ik import _logged_task_data
    from simlab.motion_planning.whole_body import vehicle_tilt
    model, request, description = physical_model
    direct = EndpointIK(ROOT/'resource')
    q, world, xyz, rotation, bounds = _logged_task_data(direct.fk, exact_horizontal)
    start = WholeBodyReference(np.r_[world[:3],Rotation.from_euler('xyz',world[3:]).as_quat()[[3,0,1,2]]],
                               np.zeros(6),np.zeros(6),q,np.zeros(4),np.zeros(4))
    # Whole-body admission uses the fixture's valid surface boundary z=0;
    # use those identical bounds for the direct solver comparison as well.
    bounds = request.limits.position_bounds[:3].copy()
    limits = replace(request.limits,vehicle_tilt_tracking_margin=.01).validate(4)
    goal = np.r_[xyz,rotation.as_quat()[[3,0,1,2]]]
    task = replace(request,start=start,goal_tool_pose=goal,limits=limits,
                   vehicle_heading=rotation.as_matrix()[:,2],base_align_weight=1.)
    pose, joints = direct.solve(q,world,xyz,rotation.as_matrix(),model.mount,model.tip,
        limits.position_bounds[3:,0],limits.position_bounds[3:,1],vehicle_bounds=bounds,
        max_vehicle_tilt=limits.reference_vehicle_tilt,
        motion_scales=np.r_[limits.velocity_limits[:3],limits.velocity_limits[6:],min(limits.velocity_limits[3:6])],
        motion_weights=task.motion_weights,vehicle_heading=task.vehicle_heading,base_align_weight=task.base_align_weight,
        time_budget=min(.2,task.time_limit*.25))
    candidates = list(model.goal_configurations(task))
    assert candidates
    expected = np.r_[pose[:3],Rotation.from_euler('xyz',pose[3:]).as_quat()[[3,0,1,2]],joints]
    actual = candidates[0]
    np.testing.assert_allclose(actual[:3],expected[:3],atol=1e-4)
    assert (Rotation.from_quat(actual[[4,5,6,3]]).inv()*Rotation.from_quat(expected[[4,5,6,3]])).magnitude() < 1e-4
    np.testing.assert_allclose(actual[7:],expected[7:],atol=1e-3)
    assert np.degrees(vehicle_tilt(actual[3:7])) < .1
    scene, _ = make_scene(model,task,description)
    result = WholeBodyRrtConnectPlanner(model,scene).plan_whole_body(task)
    assert result.is_success, result.message
    curve = WholeBodyTrajectory.from_payload(result.trajectory_representation)
    final = curve.configurations[-1]
    assert np.degrees(vehicle_tilt(final[3:7])) < .1
    for t in np.linspace(0,curve.duration,21):
        sample = curve.sample(t)
        assert scene.is_valid(np.r_[sample.vehicle_pose,sample.arm_position])
        assert model.effort_feasible(sample,task.limits)


def test_endpoint_report_is_owned_by_current_request_with_reused_solver(physical_model):
    model, request, _ = physical_model
    scene = clear_scene()
    scene.is_valid.return_value = True
    planner = WholeBodyRrtConnectPlanner(model, scene)
    successful = planner.plan_whole_body(request)
    assert successful.is_success, successful.message
    assert successful.metadata['endpoint_ik']['attempts']
    shared_solver_report = model.endpoint_ik.last_report
    assert model.endpoint_report == shared_solver_report
    # The model's request snapshot cannot change with shared solver history or
    # through a diagnostics consumer's nested mutation.
    detached = model.endpoint_report
    detached['attempts'].clear()
    assert model.endpoint_report['attempts']
    bounds = request.limits.position_bounds.copy()
    bounds[3, 0] = .5
    invalid = replace(request, limits=replace(request.limits, position_bounds=bounds))
    rejected = planner.plan_whole_body(invalid)
    assert not rejected.is_success
    assert 'source model limits' in rejected.message
    assert rejected.metadata['endpoint_ik'] == {}
    assert model.endpoint_report == {}
    # Rejection never invokes or clears the launch-owned solver.
    assert model.endpoint_ik.last_report is shared_solver_report
    assert shared_solver_report['attempts']
