"""Admission checks the actual timed reference, including initial lateral braking."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from simlab.motion_planning.trajectory_generators.ruckig import RuckigVehicleTrajectoryGenerator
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
