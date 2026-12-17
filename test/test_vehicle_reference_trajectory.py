"""One checked vehicle pose timeline retains native translation and real turns."""

import numpy as np
import pytest
from ruckig import InputParameter, Ruckig, Trajectory, Synchronization, Result
from scipy.spatial.transform import Rotation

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



@pytest.mark.parametrize('goal', [[0., 0., -2.], [0., 0., -1.]])
def test_vertical_and_stationary_goals_have_no_invented_heading(goal):
    path = configurations([[0., 0., -1.], goal], initial_yaw=.7, final_yaw=.7)
    sampler = VehicleReferenceTrajectory(calculate_vehicle_reference(settings(path), path, 'path_heading', ANGULAR, horizontal_resolution_m=.01))
    for t in np.linspace(0., sampler.duration, 21):
        reference = sampler.sample(t)
        np.testing.assert_allclose(reference.vehicle_pose[3:], path[0, 3:], atol=1e-12)
        np.testing.assert_allclose(reference.body_velocity[3:], 0., atol=1e-12)
    np.testing.assert_allclose(sampler.sample(sampler.duration).vehicle_pose[:3], goal, atol=1e-12)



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
