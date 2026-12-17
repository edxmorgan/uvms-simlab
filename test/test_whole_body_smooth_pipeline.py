"""A source-model detour must survive planning, smoothing and wire transport."""
from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import pytest

from test_whole_body_rrt import physical_model
from simlab.motion_planning.planners.whole_body import WholeBodyRrtConnectPlanner
from simlab.motion_planning.whole_body import ToolPositionConstraint
from simlab.motion_planning.trajectory_generators.whole_body import trajectory_from_payload
from simlab.motion_planning.trajectory_generators.task_curve import TaskCurveTrajectory
from simlab.motion_planning.trajectory_generators.smooth_task_curve import SmoothTaskTrajectory
from simlab.motion_planning.trajectory_generators.nonlinear_timing import PolynomialTaskTrajectory


@pytest.mark.parametrize('optional_failure', [False, True])
def test_fixed_orientation_detour_issues_smooth_admitted_source(physical_model, monkeypatch, optional_failure):
    model, base, _ = physical_model
    start = np.r_[base.start.vehicle_pose, base.start.arm_position]
    goal = start.copy()
    goal[0] += .2
    middle = start.copy()
    middle[:2] += [.1, .25]
    nodes = np.array([np.r_[model.tool_pose(q), q[7:]] for q in [start, middle, goal]])
    request = replace(base, goal_tool_pose=nodes[-1, :7], time_limit=8., collision_validation='sampled',
                      tool_position_constraint=ToolPositionConstraint(nodes[0, :3], .4))
    monkeypatch.setattr(model, 'goal_configurations', lambda _: iter([goal]))
    def collision_free(q, t=0.):
        return not (.08 < q[0] < .12 and abs(q[1]) < .06)
    scene = SimpleNamespace(validate_request=lambda _: None, time_dependent=False,
                            is_valid=collision_free)
    planner = WholeBodyRrtConnectPlanner(model, scene)
    def detour(first, goals, bounds, valid, edge_valid, *args, **kwargs):
        route = np.array([first, nodes[1], goals[0]])
        assert all(valid(q) for q in route)
        assert all(edge_valid(a, b) for a, b in zip(route[:-1], route[1:]))
        return route
    monkeypatch.setattr(planner, '_search', detour)
    stopped = TaskCurveTrajectory.from_task_path(nodes, model.assets, request.limits)
    stopped_references = stopped.sample_many(np.linspace(0., stopped.duration,
        int(np.ceil(stopped.duration/.02))+1))
    for first in range(0, len(stopped_references), model.effort_batch_size):
        assert model.effort_feasible_many(
            stopped_references[first:first+model.effort_batch_size], request.limits).all()
    assert all(scene.is_valid(np.r_[r.vehicle_pose, r.arm_position]) for r in stopped_references)
    if optional_failure:
        def failed_constructor(*args):
            raise ValueError('Source blend capability unavailable')
        monkeypatch.setattr('simlab.motion_planning.trajectory_generators.smooth_task_curve.smooth_task_route',
                            failed_constructor)
    result = planner.plan_whole_body(request)
    assert result.is_success, result.message
    assert result.metadata['graph_search_used']
    payload = json.loads(json.dumps(result.trajectory_representation, allow_nan=False))
    curve = trajectory_from_payload(payload, model.resource_directory)
    if optional_failure:
        assert type(curve) is TaskCurveTrajectory
        assert result.metadata['whole_path_timing']['status'] == 'unknown'
    else:
        assert isinstance(curve, (SmoothTaskTrajectory, PolynomialTaskTrajectory))
        geometry = getattr(curve, '_geometry', curve)
        assert isinstance(geometry, SmoothTaskTrajectory)
        assert len(curve.durations) == 1
        assert np.linalg.norm(curve.sample(curve.duration*.5).body_velocity) > .001
    assert np.linalg.norm(stopped.sample(stopped.times[1]).body_velocity) < 1e-12
    for instant in np.linspace(0., curve.duration, 301):
        reference = curve.sample(float(instant))
        configuration = np.r_[reference.vehicle_pose, reference.arm_position]
        assert scene.is_valid(configuration)
        assert request.tool_position_constraint.contains(model.tool_pose(configuration)[:3])
        assert model.effort_feasible_many([reference], request.limits).all()
        assert np.all(np.abs(np.r_[reference.body_velocity, reference.arm_velocity])
                      <= request.limits.velocity_limits*(1+1e-8))
        assert np.all(np.abs(np.r_[reference.body_acceleration, reference.arm_acceleration])
                      <= request.limits.acceleration_limits*(1+1e-8))
    for index, duration in enumerate(curve.durations):
        v, a, j = curve._unit_time_bounds(index, 64)
        assert np.all(j/duration**3 <= request.limits.jerk_limits*(1+1e-8))
    assert all(result.metadata['timing_attempts'][i]['status'] == 'feasible'
               for i in result.metadata['issued_timing_attempts'])
