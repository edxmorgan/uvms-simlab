"""Admission checks the actual timed reference, including initial lateral braking."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from simlab.motion_planning.trajectory_generators.ruckig import (
    RuckigVehicleTrajectoryGenerator, calculate_trajectory)
from simlab.planner_world import TimedTrajectoryViolation
from simlab.uvms_backend import UVMSBackendCore


def backend(world):
    owner = UVMSBackendCore.__new__(UVMSBackendCore)
    owner.fcl_world = world
    owner.dynamic_world = None
    owner.tf_buffer = object()
    owner.fcl_update_rate = 10.
    owner.scene_transition = False
    owner.task_boundary_tracking_tolerance = .01
    return owner


@pytest.mark.parametrize('unavailable', ['frames', 'monitor', 'scene'])
def test_unavailable_world_rejects_before_reading_reference(unavailable):
    world = Mock()
    world.update_from_tf.return_value = unavailable != 'frames'
    owner = backend(world)
    owner.fcl_update_rate = 0. if unavailable == 'monitor' else 10.
    owner.scene_transition = unavailable == 'scene'
    generator = Mock()
    with pytest.raises(ValueError, match='unavailable|transition'):
        owner._validate_vehicle_reference(SimpleNamespace(prefix='robot_1_'), generator)
    generator.preview_samples.assert_not_called()


@pytest.mark.parametrize('braking_obstacle', [False, True])
def test_complete_reference_checks_lateral_braking_without_advancing_execution(braking_obstacle):
    generator = RuckigVehicleTrajectoryGenerator(Mock(), 3, .02, 100)
    generator.start_from_path([0., 0., -1.], np.array([[0., 0., -1.], [1., 0., -1.]]),
        [.5]*3, [.2]*3, [1.]*3, current_velocity=[0., .3, 0.])
    generator.install_calculation(calculate_trajectory(generator.calculation_request()))
    times = np.linspace(0., generator.prepared['duration'], 501)
    points = np.array([generator.preview_position(t) for t in times])
    obstacle = points[np.argmax(points[:, 1])]
    assert obstacle[1] > .02  # Outside the original straight XYZ waypoint edge.

    class World:
        env_xyz_bounds = [-5., 5., -5., 5., -4., 0.]

        def update_from_tf(self, buffer, stamp):
            return True

        def min_distance_xyz(self, xyz):
            return np.linalg.norm(np.asarray(xyz)-obstacle)-.01 if braking_obstacle else 1.

        def planner_in_collision_at_xyz(self, xyz):
            return braking_obstacle and np.linalg.norm(np.asarray(xyz)-obstacle) <= .01

    owner = backend(World())
    elapsed = generator.elapsed
    if braking_obstacle:
        with pytest.raises(TimedTrajectoryViolation, match='trajectory'):
            owner._validate_vehicle_reference(SimpleNamespace(prefix='robot_1_'), generator)
    else:
        owner._validate_vehicle_reference(SimpleNamespace(prefix='robot_1_'), generator)
    assert generator.elapsed == elapsed


def test_continuous_bounds_allow_only_the_captured_checked_start_deviation():
    class World:
        env_xyz_bounds = [-5., 5., -5., 5., -4., 0.]

        def update_from_tf(self, buffer, stamp):
            return True

        def min_distance_xyz(self, point):
            return 1.

        def planner_in_collision_at_xyz(self, point):
            return False

    initial = 5.005
    extent = np.array([[1., initial], [0., 0.], [-1., -1.]])
    sampler = SimpleNamespace(position_bounds=lambda: extent)
    generator = SimpleNamespace(reference_sampler=sampler,
        preview_position=lambda t: np.array([initial-(initial-1.)*t/10., 0., -1.]),
        preview_samples=lambda **kw: [(t, np.array([initial-(initial-1.)*t/10., 0., -1.]))
            for t in np.linspace(0., 10., 101)],
        speed_bound=lambda: (initial-1.)/10.)
    owner = backend(World())
    robot = SimpleNamespace(prefix='robot_1_')
    owner._validate_vehicle_reference(robot, generator)
    extent[0, 1] += .00001
    with pytest.raises(ValueError, match='beyond the captured start'):
        owner._validate_vehicle_reference(robot, generator)
    initial = 5.02
    with pytest.raises(ValueError, match='outside environment bounds'):
        owner._validate_vehicle_reference(robot, generator)
    initial = 4.9
    extent[0, 1] = 5.00001
    with pytest.raises(ValueError, match='beyond the captured start'):
        owner._validate_vehicle_reference(robot, generator)
    sampler.position_bounds = None
    with pytest.raises(ValueError, match='bounds unavailable'):
        owner._validate_vehicle_reference(robot, generator)


def compiled_generator(*, start=(0., 0., -1.), goal=(1., 0., -1.),
                       yaw=np.pi, velocity=(0., 0., 0.)):
    from scipy.spatial.transform import Rotation
    from simlab.motion_planning.trajectory_generators.vehicle_reference import calculate_vehicle_reference
    generator = RuckigVehicleTrajectoryGenerator(Mock(), 3, .02, 100)
    generator.start_from_path(start, np.array([start, goal]), [.5]*3, [.2]*3, [1.]*3,
                              current_velocity=velocity)
    quaternion = Rotation.from_euler('z', yaw).as_quat()[[3, 0, 1, 2]]
    configurations = np.array([np.r_[start, quaternion], np.r_[goal, [1., 0., 0., 0.]]])
    payload = calculate_vehicle_reference(generator.calculation_request(), configurations,
        'path_heading', dict(velocity=[.3]*3, acceleration=[.2]*3, jerk=[1.]*3), horizontal_resolution_m=.01)
    generator.install_pose_calculation(payload)
    return generator


class ClearWorld:
    env_xyz_bounds = [-5., 5., -5., 5., -4., 0.]

    def update_from_tf(self, buffer, stamp):
        return True

    def min_distance_xyz(self, xyz):
        return 1.

    def planner_in_collision_at_xyz(self, xyz):
        return False


def test_compiled_reverse_start_turns_in_place_and_preview_matches():
    from scipy.spatial.transform import Rotation
    generator = compiled_generator()
    sampler = generator.reference_sampler
    assert sampler.phases[0]['kind'] == 'pose'
    turn = sampler.sample(sampler.times[1]/2.)
    np.testing.assert_allclose(turn.vehicle_pose[:3], [0., 0., -1.], atol=1e-12)
    np.testing.assert_allclose(turn.body_velocity[:3], 0., atol=1e-12)
    assert np.linalg.norm(turn.body_velocity[3:]) > .01
    translation_time = (sampler.times[1] + sampler.times[2]) / 2.
    traveling = sampler.sample(translation_time)
    rotation = Rotation.from_quat(traveling.vehicle_pose[[4, 5, 6, 3]])
    world_velocity = rotation.apply(traveling.body_velocity[:3]*[1., -1., -1.])
    assert world_velocity[0] > .01
    assert traveling.body_velocity[0] > .01
    np.testing.assert_allclose(sampler.sample(sampler.duration).vehicle_pose[3:],[1.,0.,0.,0.],atol=1e-12)
    for offset, xyz in generator.preview_samples(sample_dt=.1):
        np.testing.assert_array_equal(xyz, sampler.sample(offset).vehicle_pose[:3])
    backend(ClearWorld())._validate_vehicle_reference(SimpleNamespace(prefix='robot_1_'), generator)
    assert generator.elapsed == 0.


def test_compiled_moving_start_collision_checks_the_explicit_braking_phase():
    generator = compiled_generator(yaw=0., velocity=(0., .3, 0.))
    sampler = generator.reference_sampler
    assert sampler.phases[0]['kind'] == 'translation'
    points = np.array([sampler.sample(t).vehicle_pose[:3]
                       for t in np.linspace(0., sampler.times[1], 501)])
    obstacle = points[np.argmax(points[:, 1])]
    assert obstacle[1] > .02

    class BrakingObstacle(ClearWorld):
        def min_distance_xyz(self, xyz):
            return np.linalg.norm(np.asarray(xyz)-obstacle)-.01

        def planner_in_collision_at_xyz(self, xyz):
            return np.linalg.norm(np.asarray(xyz)-obstacle) <= .01

    with pytest.raises(TimedTrajectoryViolation, match='trajectory'):
        backend(BrakingObstacle())._validate_vehicle_reference(
            SimpleNamespace(prefix='robot_1_'), generator)
    assert generator.elapsed == 0.


def test_compiled_braking_excursion_outside_environment_is_rejected_by_exact_bounds():
    generator = compiled_generator(start=(4.99, 0., -1.), goal=(4., 0., -1.),
                                   yaw=0., velocity=(.3, 0., 0.))
    extent = generator.reference_sampler.position_bounds()
    assert extent[0, 1] > 5.01
    with pytest.raises(ValueError, match='beyond the captured start'):
        backend(ClearWorld())._validate_vehicle_reference(SimpleNamespace(prefix='robot_1_'), generator)
    assert generator.elapsed == 0.
