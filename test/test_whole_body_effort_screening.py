"""Effort screening can reject candidates, but cannot replace full admission."""
from unittest.mock import Mock

import numpy as np

from simlab.motion_planning.planners.whole_body import WholeBodyRrtConnectPlanner
from test_whole_body_lazy_policy import problem


def clear_problem():
    model, scene, request, *_ = problem()
    scene.is_valid = lambda *args: True
    scene.clearance_exceeds_interval = lambda *args, **kwargs: True
    return model, scene, request


def test_slow_duration_rejections_do_not_rescan_whole_prefixes(monkeypatch):
    model, scene, request = clear_problem()
    model.effort_feasible_many = lambda refs, _: np.array([
        np.max(np.abs(ref.body_velocity)) <= .1 for ref in refs])
    planner = WholeBodyRrtConnectPlanner(model, scene)
    result = planner.plan_whole_body(request)
    assert result.is_success, result.message
    failed = [row for row in result.metadata['timing_attempts'] if row['status'] == 'infeasible']
    assert len(failed) >= 2
    assert sum(row['dynamics_samples'] for row in failed) < 100
    assert all(row['failure_check'] == 'screening' for row in failed)
    issued = result.metadata['timing_attempts'][result.metadata['issued_timing_attempts'][0]]
    assert issued['status'] == 'feasible'
    assert issued['dynamics_samples'] >= int(np.ceil(issued['duration_sec']/.02))+1


def test_between_screen_failure_still_rejects_full_candidate(monkeypatch):
    model, scene, request = clear_problem()
    # The direct quintic's quarter/middle screens miss this force-invalid band.
    model.effort_feasible_many = lambda refs, _: np.array([
        not (.15 < ref.vehicle_pose[0] < .25) for ref in refs])
    planner = WholeBodyRrtConnectPlanner(model, scene)
    monkeypatch.setattr(planner, '_search', Mock(side_effect=ValueError('No exact whole-body path found within the planning budget')))
    result = planner.plan_whole_body(request)
    assert not result.is_success
    attempts = result.metadata['timing_attempts']
    assert attempts[0]['failure_check'] == 'full_grid'
    assert any(row.get('failure_check') == 'screening' for row in attempts[1:])
    # Roadmap subedges can pass while the direct candidate fails this band.
    assert attempts[0]['status'] == 'infeasible'
    assert not result.metadata.get('issued_timing_attempts')


def test_failed_duration_does_not_imply_monotone_feasibility(monkeypatch):
    model, scene, request = clear_problem()
    # At the middle configuration only a finite speed band is feasible. Slowing
    # beyond it becomes infeasible again, and the static hold also fails.
    # Neither monotonicity nor static infeasibility may replace actual admission.
    model.effort_feasible_many = lambda refs, _: np.array([
        abs(ref.vehicle_pose[0]) > .04 or .20 < abs(ref.body_velocity[0]) < .50
        for ref in refs])
    model.effort_failure = lambda ref, _: dict(static_violations=['fixture static overload'])
    planner = WholeBodyRrtConnectPlanner(model, scene)
    result = planner.plan_whole_body(request)
    assert result.is_success, result.message
    issued = result.metadata['timing_attempts'][result.metadata['issued_timing_attempts'][0]]
    assert issued['status'] == 'feasible'
    assert any(row.get('actuator_failure', {}).get('static_violations')
               for row in result.metadata['timing_attempts'])
    assert issued['dynamics_samples'] > issued['screening_samples']


def test_validation_capacity_is_unknown_without_physical_rejection(monkeypatch):
    from dataclasses import replace
    model, scene, request = clear_problem()
    request = replace(request, time_limit=.1)
    planner = WholeBodyRrtConnectPlanner(model, scene, validation_dt=1e-6)
    geometry_after_unknown = []
    def seed(start, goals, bounds, valid, edge_valid, *args, **kwargs):
        # The physical admission result must not poison the geometry cache.
        geometry_after_unknown.append(edge_valid(start, goals[0]))
        raise ValueError('No exact whole-body path found within the planning budget')
    monkeypatch.setattr(planner, '_search', seed)
    result = planner.plan_whole_body(request)
    assert not result.is_success
    attempts = result.metadata['timing_attempts']
    assert attempts and all(row['status'] == 'unknown' for row in attempts)
    assert result.metadata['admission_unknowns']
    assert all(row['dynamics_samples'] == 0 for row in attempts)
    assert geometry_after_unknown == [True]


def test_nonfinite_effort_is_unknown_without_retiming_as_force_violation(monkeypatch):
    from dataclasses import replace
    model, scene, request = clear_problem()
    request = replace(request, time_limit=.1)
    model.effort_feasible_many = lambda refs, _: np.zeros(len(refs), dtype=bool)
    model.effort_failure = lambda *_: dict(timed_violations=[dict(finite=False, effort=None)])
    planner = WholeBodyRrtConnectPlanner(model, scene)
    geometry_after_unknown = []
    def seed(start, goals, bounds, valid, edge_valid, *args, **kwargs):
        # The physical admission result must not poison the geometry cache.
        geometry_after_unknown.append(edge_valid(start, goals[0]))
        raise ValueError('No exact whole-body path found within the planning budget')
    monkeypatch.setattr(planner, '_search', seed)
    result = planner.plan_whole_body(request)
    assert not result.is_success
    attempts = result.metadata['timing_attempts']
    assert attempts and all(row['status'] == 'unknown' for row in attempts)
    assert all(row['attempt'] == 0 for row in attempts)
    assert all('Nonfinite' in row['reason'] for row in result.metadata['admission_unknowns'])
    assert geometry_after_unknown == [True]
