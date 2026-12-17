from pathlib import Path
import numpy as np
import pytest
from simlab.motion_planning.trajectory_generators.smooth_task_curve import SmoothTaskTrajectory, load_smooth_kernel
from simlab.motion_planning.trajectory_generators.task_curve import load_task_curve_assets
from simlab.motion_planning.trajectory_generators.whole_body import trajectory_from_payload

RESOURCE = Path(__file__).parents[1]/'resource'


@pytest.mark.parametrize('arm_bend', [0., .15])
def test_smooth_source_corner_passage_and_transport(arm_bend):
    assets = load_task_curve_assets(str(RESOURCE))
    nodes = np.array([[0, 0, -2, 1, 0, 0, 0, 3.1, .7, .4, 2.1],
                      [.2, .2, -2, 1, 0, 0, 0, 3.1, .7, .4, 2.1]])
    controls = np.tile(np.r_[nodes[0, :3], nodes[0, 7:]][:, None], (1, 6))
    controls[0] = [0, .05, .15, .2, .2, .2]
    controls[1] = [0, 0, 0, .05, .15, .2]
    controls[3] += np.array([0, .5, 1, 1, .5, 0])*arm_bend
    curve = SmoothTaskTrajectory(nodes, [5.], assets, controls=[controls],
        kernel=load_smooth_kernel(str(RESOURCE)))
    midpoint = curve.sample(2.5)
    assert np.linalg.norm(midpoint.body_velocity) > .01
    h = 1e-5
    velocity_difference = (curve.sample(2.5+h).body_velocity-curve.sample(2.5-h).body_velocity)/(2*h)
    np.testing.assert_allclose(velocity_difference, midpoint.body_acceleration, atol=1e-8)
    decoded = trajectory_from_payload(curve.as_payload(), RESOURCE)
    for t in np.linspace(0, 5, 21):
        np.testing.assert_array_equal(curve.sample(t).vehicle_pose, decoded.sample(t).vehicle_pose)
    for s in np.linspace(0, 1, 101):
        jets = curve.path_jet_at(0, s)
        for jet, bound in zip(jets[1:], curve.path_derivative_bounds(0)):
            assert np.all(np.abs(jet) <= bound)


def test_polynomial_timing_keeps_smooth_geometry_and_transport():
    from simlab.motion_planning.trajectory_generators.task_curve import TaskCurveTrajectory
    from simlab.motion_planning.trajectory_generators.smooth_task_curve import smooth_task_route
    from simlab.motion_planning.trajectory_generators.nonlinear_timing import PolynomialTaskTrajectory
    assets = load_task_curve_assets(str(RESOURCE))
    nodes = np.array([[0, 0, -2, 1, 0, 0, 0, 3.1, .7, .4, 2.1],
                      [.2, 0, -2, 1, 0, 0, 0, 3.1, .7, .4, 2.1],
                      [.2, .2, -2, 1, 0, 0, 0, 3.1, .7, .4, 2.1]])
    source = smooth_task_route(TaskCurveTrajectory(nodes, [3., 3.], assets), RESOURCE)
    curve = PolynomialTaskTrajectory.from_geometry(source, [6.], [[0, 0, 0, .2, .6, 1, 1, 1]])
    decoded = trajectory_from_payload(curve.as_payload(), RESOURCE)
    for progress in np.linspace(0, 1, 21):
        np.testing.assert_array_equal(curve.configuration_at(0, progress), source.configuration_at(0, progress))
    for time in np.linspace(0, 6, 31):
        np.testing.assert_array_equal(curve.sample(time).vehicle_pose, decoded.sample(time).vehicle_pose)
    assert np.linalg.norm(decoded.sample(3).body_velocity) > .01
