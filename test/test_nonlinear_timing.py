from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from simlab.motion_planning.trajectory_generators.task_curve import TaskCurveTrajectory, load_task_curve_assets
from simlab.motion_planning.trajectory_generators.nonlinear_timing import PolynomialTaskTrajectory, optimize_task_timing
from simlab.motion_planning.trajectory_generators.whole_body import trajectory_from_payload
from simlab.motion_planning.whole_body import WholeBodyLimits

RESOURCE = Path(__file__).parents[1]/'resource'


def path():
    assets = load_task_curve_assets(str(RESOURCE))
    rows = np.array([[0., 0., -2., 1., 0., 0., 0., 3.1, .7, .4, 2.1],
                     [.1, 0., -2., 1., 0., 0., 0., 3.1, .7, .4, 2.1],
                     [.1, .1, -2., 1., 0., 0., 0., 3.1, .7, .4, 2.1]])
    return TaskCurveTrajectory(rows, [4., 4.], assets)


def test_transport_and_corner_boundary():
    source = path()
    trajectory = PolynomialTaskTrajectory(source.task_nodes, source.durations, source.assets,
        progress_controls=[[0, 0, 0, .1, .6, 1, 1, 1]]*2)
    decoded = trajectory_from_payload(trajectory.as_payload(), RESOURCE)
    for t in np.linspace(0, trajectory.duration, 31):
        a, b = trajectory.sample(t), decoded.sample(t)
        np.testing.assert_array_equal(a.vehicle_pose, b.vehicle_pose)
        np.testing.assert_array_equal(a.body_velocity, b.body_velocity)
    at_corner = trajectory.sample(4.)
    np.testing.assert_allclose(at_corner.body_velocity, 0, atol=1e-12)
    np.testing.assert_allclose(at_corner.body_acceleration, 0, atol=1e-12)
    h = 1e-5
    t = 1.3
    numerical = (trajectory.sample(t+h).body_velocity-trajectory.sample(t-h).body_velocity)/(2*h)
    np.testing.assert_allclose(numerical, trajectory.sample(t).body_acceleration, atol=1e-8)
    bound = trajectory.derivative_bounds()
    for i in range(2):
        for t in np.linspace(trajectory.times[i], trajectory.times[i+1], 101):
            sample = trajectory.sample(t)
            assert np.all(np.abs(sample.body_velocity) <= bound[i, 0, :6])
            assert np.all(np.abs(sample.body_acceleration) <= bound[i, 1, :6])


def test_optimizer_proposes_admissible_source_timing_and_checks_budget():
    source = path()
    limits = WholeBodyLimits([[-10, 10]]*3+[[.01, 5.7]]*4,
        [.2]*10, [.3]*10, tuple(str(i) for i in range(12)), [[-30, 30]]*12,
        jerk_limits=[1.]*10, max_vehicle_tilt=.1745).validate(4)
    model = SimpleNamespace(actuator_efforts_many=lambda refs: np.zeros((len(refs), 12)))
    calls = []
    candidate, diagnostics = optimize_task_timing(source, model, limits, lambda: calls.append(1))
    assert diagnostics['status'] == 'candidate'
    assert candidate.duration < source.duration
    assert len(calls) > 10
    assert np.all(candidate.derivative_bounds() <= np.array([limits.velocity_limits,
        limits.acceleration_limits, limits.jerk_limits])+1e-8)
    def expired():
        raise TimeoutError('expired')
    with pytest.raises(TimeoutError):
        optimize_task_timing(source, model, limits, expired)


@pytest.mark.parametrize('controls', [
    [0, 0, .01, .3, .7, 1, 1, 1],
    [0, 0, 0, .8, .2, 1, 1, 1],
    [0, 0, 0, np.nan, .7, 1, 1, 1],
])
def test_invalid_progress_laws_rejected(controls):
    source = path()
    with pytest.raises(ValueError, match='Bernstein'):
        PolynomialTaskTrajectory(source.task_nodes, source.durations, source.assets,
                                 progress_controls=[controls]*2)


def test_unconstrained_timing_is_explicitly_unsupported():
    from simlab.motion_planning.trajectory_generators.whole_body import WholeBodyTrajectory
    source = path()
    unconstrained = WholeBodyTrajectory(source.configurations, source.durations)
    result, diagnostic = optimize_task_timing(unconstrained, None, None, lambda: None)
    assert result is None
    assert diagnostic['status'] == 'unknown'
    assert 'Unsupported source geometry' in diagnostic['message']
    np.testing.assert_array_equal(unconstrained.durations, source.durations)
