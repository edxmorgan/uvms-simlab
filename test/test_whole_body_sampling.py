"""Admission batches preserve the issued curve and its body-frame derivatives."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from simlab.motion_planning.trajectory_generators.whole_body import WholeBodyTrajectory


def trajectory():
    rows = np.array([[0., 0., -2., 1., 0., 0., 0., .5, .7],
                     [.4, -.2, -2.1, 1., 0., 0., 0., .8, .4],
                     [.7, .1, -2.2, 1., 0., 0., 0., .6, .9]])
    rows[:, 3:7] = Rotation.from_euler('xyz', [[0., 0., .2], [.1, -.05, 1.],
                                             [-.05, .1, 1.4]]).as_quat()[:, [3, 0, 1, 2]]
    return WholeBodyTrajectory(rows, [2., 3.])


def test_batched_reference_derivatives_match_motion_in_measured_body_coordinates():
    curve = trajectory()
    times = np.array([.4, 1., 1.6, 2.6, 3.5, 4.4])
    step = 1e-5
    before = curve.sample_many(times-step)
    current = curve.sample_many(times)
    after = curve.sample_many(times+step)
    flip = np.array([1., -1., -1.])
    for left, center, right in zip(before, current, after):
        rotation = Rotation.from_quat(center.vehicle_pose[[4, 5, 6, 3]])
        world_velocity = (right.vehicle_pose[:3]-left.vehicle_pose[:3])/(2*step)
        np.testing.assert_allclose(center.body_velocity[:3], rotation.inv().apply(world_velocity)*flip,
                                   rtol=1e-7, atol=1e-9)
        angular = (Rotation.from_quat(left.vehicle_pose[[4, 5, 6, 3]]).inv()
                   * Rotation.from_quat(right.vehicle_pose[[4, 5, 6, 3]])).as_rotvec()/(2*step)
        np.testing.assert_allclose(center.body_velocity[3:], angular*flip, rtol=1e-7, atol=1e-9)
        np.testing.assert_allclose(center.body_acceleration,
            (right.body_velocity-left.body_velocity)/(2*step), rtol=1e-7, atol=1e-9)
        np.testing.assert_allclose(center.arm_velocity,
            (right.arm_position-left.arm_position)/(2*step), rtol=1e-7, atol=1e-9)
        np.testing.assert_allclose(center.arm_acceleration,
            (right.arm_velocity-left.arm_velocity)/(2*step), rtol=1e-7, atol=1e-9)


def test_batch_preserves_unsorted_repeated_samples_and_rest_at_all_knots():
    curve = trajectory()
    times = [5., .7, 2., 0., .7, 5.]
    samples = curve.sample_many(times)
    for time, reference in zip(times, samples):
        scalar = curve.sample(time)
        for name in reference.__dataclass_fields__:
            np.testing.assert_allclose(getattr(reference, name), getattr(scalar, name), atol=1e-14)
    for instant, row in zip(curve.times, curve.configurations):
        reference = curve.sample(instant)
        np.testing.assert_allclose(reference.vehicle_pose, row[:7], atol=1e-14)
        np.testing.assert_allclose(reference.arm_position, row[7:], atol=1e-14)
        np.testing.assert_allclose(reference.body_velocity, 0., atol=1e-14)
        np.testing.assert_allclose(reference.body_acceleration, 0., atol=1e-14)
        np.testing.assert_allclose(reference.arm_velocity, 0., atol=1e-14)
        np.testing.assert_allclose(reference.arm_acceleration, 0., atol=1e-14)
    assert curve.sample_many([]) == []


@pytest.mark.parametrize('times', [[-.1], [5.1], [float('nan')], [[1.]]])
def test_invalid_admission_sample_grids_are_rejected(times):
    with pytest.raises(ValueError, match='outside trajectory domain'):
        trajectory().sample_many(times)


def test_admitted_edges_join_exactly_including_quaternion_sign():
    curve = trajectory()
    first = WholeBodyTrajectory(curve.configurations[:2], [2.])
    rows = curve.configurations[1:].copy()
    rows[:, 3:7] *= -1
    second = WholeBodyTrajectory(rows, [3.])
    combined = WholeBodyTrajectory.concatenate([first, second])
    for t in np.linspace(0., curve.duration, 41):
        expected = first.sample(t) if t <= 2. else second.sample(t-2.)
        actual = combined.sample(t)
        np.testing.assert_allclose(actual.vehicle_pose[:3], expected.vehicle_pose[:3], atol=1e-14)
        assert abs(np.dot(actual.vehicle_pose[3:], expected.vehicle_pose[3:])) == pytest.approx(1.)
        np.testing.assert_allclose(actual.body_velocity, expected.body_velocity, atol=1e-14)
        np.testing.assert_allclose(actual.arm_position, expected.arm_position, atol=1e-14)
    rows[0, 0] += 5e-12
    with pytest.raises(ValueError, match='exact boundary'):
        WholeBodyTrajectory.concatenate([first, WholeBodyTrajectory(rows, [3.])])
