"""Effort diagnostics expose the same source equations used for admission."""
import json
from dataclasses import replace

import numpy as np
import pytest

from simlab.utils.frames import PoseX
from test_whole_body_rrt import physical_model


def test_raw_effort_matrix_matches_independent_source_calls(physical_model):
    model, request, _ = physical_model
    first = request.start
    moving = replace(first, body_velocity=np.array([.1, -.04, .02, .03, -.02, .01]),
        body_acceleration=np.array([.2, .1, -.1, .03, .02, -.04]),
        arm_velocity=np.array([.1, -.1, .02, .03]),
        arm_acceleration=np.array([.2, -.1, .15, -.05]))
    references = [first, moving]
    expected = []
    for reference in references:
        xyz, rpy = PoseX.from_pose(xyz=reference.vehicle_pose[:3], rot=reference.vehicle_pose[3:],
            rot_rep='quat_wxyz', frame='NWU').get_pose(frame='NED', rot_rep='euler_xyz')
        wrench = np.asarray(model.vehicle_inverse(np.r_[xyz, rpy], reference.body_velocity,
            reference.body_acceleration, model.nominal.vehicle_baseline,
            model.nominal.current_velocity)).ravel()
        torque = np.asarray(model.arm_inverse(reference.arm_position, reference.arm_velocity,
            reference.arm_acceleration, model.nominal.arm_baseline)).ravel()
        expected.append(np.r_[model.allocator@wrench, torque])
    np.testing.assert_allclose(model.actuator_efforts_many(references), expected, atol=2e-14)
    matrix = np.asarray(expected)
    np.testing.assert_array_equal(model.effort_feasible_many(references, request.limits),
        np.isfinite(matrix).all(axis=1)
        & (matrix >= request.limits.effort_bounds[:, 0]).all(axis=1)
        & (matrix <= request.limits.effort_bounds[:, 1]).all(axis=1))
    assert model.actuator_efforts_many([]).shape == (0, len(request.limits.actuator_names))
    assert model.effort_feasible_many([], request.limits).shape == (0,)
    with pytest.raises(ValueError, match='batch exceeds'):
        model.actuator_efforts_many([first]*(model.effort_batch_size+1))


def test_effort_failure_compares_one_stationary_hold_in_one_batch(physical_model, monkeypatch):
    model, request, _ = physical_model
    reference = replace(request.start, body_velocity=np.ones(6), body_acceleration=np.ones(6)*2,
        arm_velocity=np.ones(4)*3, arm_acceleration=np.ones(4)*4)
    matrix = np.zeros((2, len(request.limits.actuator_names)))
    matrix[0, 0] = request.limits.effort_bounds[0, 1]+1.
    matrix[1, -1] = request.limits.effort_bounds[-1, 0]-1.
    calls = []
    def efforts(references):
        calls.append(references)
        return matrix
    monkeypatch.setattr(model, 'actuator_efforts_many', efforts)
    report = model.effort_failure(reference, request.limits)
    assert len(calls) == 1 and len(calls[0]) == 2
    assert calls[0][0] is reference
    hold = calls[0][1]
    np.testing.assert_array_equal(hold.vehicle_pose, reference.vehicle_pose)
    np.testing.assert_array_equal(hold.arm_position, reference.arm_position)
    for field in ('body_velocity', 'body_acceleration', 'arm_velocity', 'arm_acceleration'):
        assert not np.any(getattr(hold, field))
    assert report['timed_violations'] == [dict(actuator_index=0,
        actuator_name=request.limits.actuator_names[0], effort=float(matrix[0, 0]),
        bounds=request.limits.effort_bounds[0].tolist(), finite=True)]
    assert report['static_violations'][0]['actuator_name'] == request.limits.actuator_names[-1]
    assert report['static_configuration_only']
    json.dumps(report, allow_nan=False)


def test_nonfinite_efforts_are_rejected_and_json_safe(physical_model, monkeypatch):
    model, request, _ = physical_model
    matrix = np.zeros((2, len(request.limits.actuator_names)))
    matrix[0, :3] = [np.nan, np.inf, -np.inf]
    matrix[1, 0] = np.nan
    monkeypatch.setattr(model, 'actuator_efforts_many', lambda _: matrix)
    assert not model.effort_feasible_many([request.start]*2, request.limits).any()
    report = model.effort_failure(request.start, request.limits)
    assert len(report['timed_violations']) == 3
    assert all(item['effort'] is None and not item['finite']
        for item in report['timed_violations'])
    json.dumps(report, allow_nan=False)


def test_single_effort_api_still_respects_overridden_boolean_batch(physical_model, monkeypatch):
    model, request, _ = physical_model
    monkeypatch.setattr(model, 'effort_feasible_many', lambda references, _: np.zeros(len(references), bool))
    assert not model.effort_feasible(request.start, request.limits)
