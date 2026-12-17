"""One checked vehicle pose timeline retains native translation and real turns."""
import copy
import json
from unittest.mock import Mock

import numpy as np
import pytest
from ruckig import InputParameter, Ruckig, Trajectory, Synchronization, Result
from scipy.spatial.transform import Rotation

from simlab.motion_planning.trajectory_generators.ruckig import RuckigVehicleTrajectoryGenerator
from simlab.motion_planning.trajectory_generators.vehicle_reference import (
    calculate_vehicle_reference, VehicleReferenceTrajectory)


ANGULAR = dict(velocity=[.2]*3, acceleration=[.2]*3, jerk=[1.]*3)


def configurations(positions, initial_yaw=0., final_yaw=0.):
    positions = np.asarray(positions, float)
    quat = Rotation.from_euler('z', initial_yaw).as_quat()[[3, 0, 1, 2]]
    result = np.column_stack((positions, np.tile(quat, (len(positions), 1))))
    result[-1, 3:] = Rotation.from_euler('z', final_yaw).as_quat()[[3, 0, 1, 2]]
    return result


def settings(path, velocity=None, acceleration=None):
    return dict(current_position=path[0, :3].tolist(), target_position=path[-1, :3].tolist(),
        intermediate_positions=path[1:-1, :3].tolist(),
        current_velocity=[0.]*3 if velocity is None else list(velocity),
        current_acceleration=[0.]*3 if acceleration is None else list(acceleration),
        target_velocity=[0.]*3, target_acceleration=[0.]*3,
        max_velocity=[.15]*3, max_acceleration=[.2]*3, max_jerk=[.5]*3)


def world_derivatives(reference):
    rotation = Rotation.from_quat(reference.vehicle_pose[[4, 5, 6, 3]])
    velocity = rotation.apply(reference.body_velocity[:3]*[1., -1., -1.])
    return velocity


def test_constant_attitude_translation_matches_native_ruckig_exactly():
    path = configurations([[0., 0., -1.], [.7, .2, -1.3]])
    parameters = settings(path)
    payload = calculate_vehicle_reference(parameters, path, 'hold', ANGULAR, horizontal_resolution_m=.01)
    sampler = VehicleReferenceTrajectory(payload)
    assert len(payload['phases']) == 1 and payload['phases'][0]['kind'] == 'translation'
    inp = InputParameter(3)
    for name, value in parameters.items():
        if name != 'intermediate_positions':
            setattr(inp, name, value)
    inp.synchronization = Synchronization.Phase
    native = Trajectory(3)
    assert Ruckig(3, .01).calculate(inp, native) in (Result.Working, Result.Finished)
    assert sampler.duration == native.duration
    for t in np.linspace(0., sampler.duration, 101):
        reference = sampler.sample(t)
        position, velocity, acceleration = map(np.asarray, native.at_time(t))
        np.testing.assert_allclose(reference.vehicle_pose[:3], position, atol=1e-12)
        np.testing.assert_allclose(world_derivatives(reference), velocity, atol=1e-12)
        np.testing.assert_allclose(reference.body_acceleration[:3]*[1., -1., -1.], acceleration, atol=1e-12)


def test_selected_pose_twist_and_acceleration_are_consistent():
    path = configurations([[0., 0., -1.], [-.7, -.2, -1.3]], initial_yaw=.4, final_yaw=-.3)
    sampler = VehicleReferenceTrajectory(calculate_vehicle_reference(settings(path), path, 'path_heading', ANGULAR, horizontal_resolution_m=.01))
    assert any(phase['kind']=='pose' for phase in sampler.phases)
    for left, right in zip(sampler.times[:-1], sampler.times[1:]):
        for t in np.linspace(left+.001, right-.001, 17):
            h = 1e-5
            a, b, c = [sampler.sample(t+dt) for dt in (-h, 0., h)]
            np.testing.assert_allclose(world_derivatives(b),
                (c.vehicle_pose[:3]-a.vehicle_pose[:3])/(2*h), atol=1e-8)
            angular = (Rotation.from_quat(a.vehicle_pose[[4, 5, 6, 3]]).inv()
                       * Rotation.from_quat(c.vehicle_pose[[4, 5, 6, 3]])).as_rotvec()/(2*h)*[1., -1., -1.]
            np.testing.assert_allclose(b.body_velocity[3:], angular, atol=1e-8)
            np.testing.assert_allclose(b.body_acceleration,
                (c.body_velocity-a.body_velocity)/(2*h), atol=1e-8)
            assert np.all(np.abs(b.body_velocity[3:]) <= np.array(ANGULAR['velocity'])+1e-10)
            assert np.all(np.abs(b.body_acceleration[3:]) <= np.array(ANGULAR['acceleration'])+1e-10)
            jerk = (c.body_acceleration[3:]-a.body_acceleration[3:])/(2*h)
            assert np.all(np.abs(jerk) <= np.array(ANGULAR['jerk'])+1e-8)
    for t in sampler.times[1:-1]:
        a, b = sampler.sample(t-1e-7), sampler.sample(t+1e-7)
        np.testing.assert_allclose(a.vehicle_pose[:3], b.vehicle_pose[:3], atol=1e-10)
        assert (Rotation.from_quat(a.vehicle_pose[[4, 5, 6, 3]]).inv()
                * Rotation.from_quat(b.vehicle_pose[[4, 5, 6, 3]])).magnitude() < 1e-10
        np.testing.assert_allclose(a.body_velocity, b.body_velocity, atol=1e-8)
        np.testing.assert_allclose(a.body_acceleration, b.body_acceleration, atol=1e-6)
    last = sampler.sample(sampler.duration)
    np.testing.assert_allclose(last.vehicle_pose, path[-1], atol=1e-12)
    np.testing.assert_allclose(last.body_velocity, 0., atol=1e-12)
    np.testing.assert_allclose(last.body_acceleration, 0., atol=1e-12)


@pytest.mark.parametrize('points', [
    [[0., 0., -1.], [.5, 0., -1.], [.5, .5, -1.]],
    [[0., 0., -1.], [.5, 0., -1.], [0., 0., -1.]],
])
def test_dense_collinear_waypoints_do_not_add_turns_and_real_corners_are_preserved(points):
    sparse = configurations(points)
    dense_positions = np.vstack([np.linspace(a, b, 31)[:-1] for a, b in zip(sparse[:-1, :3], sparse[1:, :3])]
                               + [sparse[-1:, :3]])
    dense = configurations(dense_positions)
    expected = calculate_vehicle_reference(settings(sparse), sparse, 'path_heading', ANGULAR, horizontal_resolution_m=.01)
    actual = calculate_vehicle_reference(settings(dense), dense, 'path_heading', ANGULAR, horizontal_resolution_m=.01)
    assert actual == expected
    trajectory = VehicleReferenceTrajectory(actual)
    assert len([p for p in actual['phases'] if p['kind'] == 'translation']) == 2
    assert len(actual['phases']) <= 4
    samples = np.array([trajectory.sample(t).vehicle_pose[:3] for t in trajectory.times])
    assert any(np.linalg.norm(p-sparse[1, :3]) < 1e-12 for p in samples)


@pytest.mark.parametrize('velocity', [[.1, .02, -.01], [.25, -.05, .02], [0., 0., 0.]])
def test_moving_seed_preserves_native_initial_position_velocity_acceleration_and_braking_excursion(velocity):
    path = configurations([[0., 0., -1.], [.7, 0., -1.]], initial_yaw=.4)
    acceleration = [.03, -.02, .01]
    payload = calculate_vehicle_reference(settings(path, velocity, acceleration), path, 'path_heading', ANGULAR, horizontal_resolution_m=.01)
    sampler = VehicleReferenceTrajectory(payload)
    first = sampler.sample(0.)
    np.testing.assert_array_equal(first.vehicle_pose, path[0])
    np.testing.assert_allclose(world_derivatives(first), velocity, atol=1e-12)
    rotation = Rotation.from_quat(first.vehicle_pose[[4, 5, 6, 3]])
    np.testing.assert_allclose(rotation.apply(first.body_acceleration[:3]*[1., -1., -1.]), acceleration, atol=1e-12)
    brake_end = sampler.times[1]
    np.testing.assert_allclose(sampler.sample(brake_end).vehicle_pose[:3], path[0, :3], atol=1e-12)
    for t in (brake_end-1e-7, brake_end+1e-7):
        np.testing.assert_allclose(sampler.sample(t).body_velocity, 0., atol=1e-7)
    # Returning to the departure position must not hide its actual braking
    # excursion from the preview or broad bounds used for collision admission.
    braking_positions = np.array([sampler.sample(t).vehicle_pose[:3] for t in np.linspace(0., brake_end, 101)])
    assert np.max(np.linalg.norm(braking_positions-path[0, :3], axis=1)) > 1e-8
    assert sampler.speed_bound()+1e-10 >= max(np.linalg.norm(world_derivatives(sampler.sample(t)))
                                             for t in np.linspace(0., brake_end, 101))
    bounds = sampler.position_bounds()
    assert np.all(braking_positions >= bounds[:, 0]-1e-10)
    assert np.all(braking_positions <= bounds[:, 1]+1e-10)


def test_sampler_owns_payload_and_preview_does_not_start_or_advance_execution():
    path = configurations([[0., 0., -1.], [-.4, 0., -1.]])
    parameters = settings(path)
    captured_path, captured_parameters = path.copy(), copy.deepcopy(parameters)
    payload = calculate_vehicle_reference(parameters, path, 'path_heading', ANGULAR, horizontal_resolution_m=.01)
    np.testing.assert_array_equal(path, captured_path)
    assert parameters == captured_parameters
    before = copy.deepcopy(payload)
    generator = RuckigVehicleTrajectoryGenerator(Mock(), 3, .01, 100)
    generator.install_pose_calculation(payload)
    original = generator.reference_sampler.sample(generator.reference_sampler.duration/2)
    payload['configurations'][0][0] = 99.
    payload['phases'][0]['duration'] = 99.
    last=payload['phases'][-1]
    if last['kind']=='pose':
        last['trajectory']['configurations'][-1][0]=99.
    else:
        last['pose'][3]=.5
    with pytest.raises(ValueError):
        generator.reference_sampler.configurations[0, 0] = 99.
    elapsed, active = generator.elapsed, generator.active
    assert generator.execution_start is None
    for offset, position in generator.preview_samples():
        expected = generator.reference_sampler.sample(offset)
        np.testing.assert_array_equal(position, expected.vehicle_pose[:3])
        position[:] = 99.
    assert generator.elapsed == elapsed and generator.active == active
    assert generator.execution_start is None
    np.testing.assert_array_equal(generator.reference_sampler.sample(generator.reference_sampler.duration/2).vehicle_pose,
                                  original.vehicle_pose)
    restored = VehicleReferenceTrajectory(json.loads(json.dumps(before)))
    np.testing.assert_array_equal(restored.sample(restored.duration/2).vehicle_pose, original.vehicle_pose)
    assert generator.speed_bound() > 0.
    sample = generator.reference_at(.1)
    np.testing.assert_array_equal(sample.vehicle_pose, restored.sample(.1).vehicle_pose)
    assert generator.elapsed == .1
    final = generator.reference_at(restored.duration+1.)
    np.testing.assert_allclose(final.body_velocity, 0., atol=1e-12)
    assert not generator.active and generator.last_result == Result.Finished


def test_fresh_path_start_cannot_expose_the_previous_pose_timeline():
    path = configurations([[0., 0., -1.], [-.4, 0., -1.]])
    generator = RuckigVehicleTrajectoryGenerator(Mock(), 3, .01, 100)
    generator.install_pose_calculation(calculate_vehicle_reference(settings(path), path, 'path_heading', ANGULAR, horizontal_resolution_m=.01))
    generator.reference_at(1.)
    generator.execution_start = 100.
    generator.start_from_path([2., 0., -1.], [[2., 0., -1.], [3., 0., -1.]],
                              [.15]*3, [.2]*3, [.5]*3)
    assert generator.reference_sampler is None and generator.execution_start is None
    assert generator.preview_samples() == []
    np.testing.assert_array_equal(generator.current_reference()[0], [2., 0., -1.])


@pytest.mark.parametrize('goal', [[0., 0., -2.], [0., 0., -1.]])
def test_vertical_and_stationary_goals_have_no_invented_heading(goal):
    path = configurations([[0., 0., -1.], goal], initial_yaw=.7, final_yaw=.7)
    sampler = VehicleReferenceTrajectory(calculate_vehicle_reference(settings(path), path, 'path_heading', ANGULAR, horizontal_resolution_m=.01))
    for t in np.linspace(0., sampler.duration, 21):
        reference = sampler.sample(t)
        np.testing.assert_allclose(reference.vehicle_pose[3:], path[0, 3:], atol=1e-12)
        np.testing.assert_allclose(reference.body_velocity[3:], 0., atol=1e-12)
    np.testing.assert_allclose(sampler.sample(sampler.duration).vehicle_pose[:3], goal, atol=1e-12)


@pytest.mark.parametrize('horizontal', [.000246, .01])
def test_arrival_resolution_does_not_force_turns_for_small_travel(horizontal):
    path = configurations([[0., 0., -1.], [-horizontal, 0., -1.2],
                           [-horizontal, 0., -1.4]], initial_yaw=.7, final_yaw=.7)
    payload = calculate_vehicle_reference(settings(path), path, 'path_heading', ANGULAR,
                                          horizontal_resolution_m=.01)
    sampler = VehicleReferenceTrajectory(payload)
    assert sampler.heading_horizontal_resolution_m == .01
    assert all(phase['kind'] == 'translation' for phase in sampler.phases)
    for t in np.linspace(0., sampler.duration, 51):
        np.testing.assert_allclose(sampler.sample(t).body_velocity[3:], 0., atol=1e-12)
    np.testing.assert_allclose(sampler.sample(sampler.duration).vehicle_pose[:3], path[-1, :3], atol=1e-12)
    assert any(np.linalg.norm(sampler.sample(t).vehicle_pose[:3]-path[1, :3]) < 1e-12
               for t in sampler.times)


def test_path_heading_turns_before_a_goal_behind_the_vehicle():
    path = configurations([[0., 0., -2.7], [-5.7, 0., -2.7]])
    payload = calculate_vehicle_reference(settings(path), path, 'path_heading', ANGULAR,
                                          horizontal_resolution_m=.01)
    sampler = VehicleReferenceTrajectory(payload)
    assert [phase['kind'] for phase in sampler.phases] == ['pose', 'translation', 'pose']
    np.testing.assert_allclose(sampler.sample(sampler.times[1]).vehicle_pose[:3], path[0, :3])
    transit = sampler.sample((sampler.times[1] + sampler.times[2]) / 2.)
    assert transit.body_velocity[0] > 0.
    np.testing.assert_allclose(transit.body_velocity[1:3], 0., atol=1e-12)
    np.testing.assert_allclose(sampler.sample(sampler.duration).vehicle_pose, path[-1], atol=1e-12)
