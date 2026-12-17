"""Travel heading belongs to the exact checked connection, not the executor."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from simlab.motion_planning.heading import heading_connection, compile_heading_path
from simlab.motion_planning.heading import rank_heading_connections
from simlab.motion_planning.motion_cost import trajectory_cost
from simlab.motion_planning.whole_body import DEFAULT_MOTION_WEIGHTS
from simlab.motion_planning.trajectory_generators.whole_body import WholeBodyTrajectory
from simlab.motion_planning.whole_body import WholeBodyLimits


def configuration(xyz, yaw=0., joints=(3.1, .7, .4, 2.1)):
    q = Rotation.from_euler('z', yaw).as_quat()[[3, 0, 1, 2]]
    return np.r_[xyz, q, joints]


def limits(count=4):
    return WholeBodyLimits([[-10, 10]]*3+[[0, 6]]*count,
        [.15]*3+[.2]*3+[.3]*count, [.1]*3+[.2]*3+[.5]*count,
        tuple(f'actuator_{i}' for i in range(8+count)), [[-30, 30]]*(8+count),
        jerk_limits=[1.]*(6+count), max_vehicle_tilt=.1745).validate(count)


@pytest.mark.parametrize('distance',[.0001,.00999,.01001,.088])
def test_soft_heading_prefers_economical_small_reverse_corrections(distance):
    a=configuration([0.,0.,-2.],np.pi)
    b=configuration([distance,0.,-2.],np.pi)
    bounds=limits()
    candidates=rank_heading_connections(a,b,horizontal_resolution_m=.01,
        evaluate=lambda path:WholeBodyTrajectory.from_path(path,bounds),
        score=lambda curve:trajectory_cost(curve,bounds,DEFAULT_MOTION_WEIGHTS,heading_mode='path_heading'))
    assert candidates[0].kind=='direct'
    for candidate in candidates:
        np.testing.assert_array_equal(candidate.path[[0,-1]],[a,b])
        assert not candidate.path.flags.writeable


def test_soft_heading_has_useful_intermediate_choices_for_long_travel():
    a,b=configuration([0.,0.,-2.],np.pi),configuration([10.,0.,-2.],np.pi)
    bounds=limits()
    candidates=rank_heading_connections(a,b,horizontal_resolution_m=.01,
        evaluate=lambda path:WholeBodyTrajectory.from_path(path,bounds),
        score=lambda curve:trajectory_cost(curve,bounds,DEFAULT_MOTION_WEIGHTS,heading_mode='path_heading'))
    assert candidates[0].kind.startswith('transit_yaw:')
    direct=next(candidate for candidate in candidates if candidate.kind=='direct')
    assert candidates[0].cost.total < direct.cost.total


def test_reverse_goal_turns_before_translation_and_reaches_exact_endpoint():
    a, b = configuration([0., 0., -2.]), configuration([-2., 0., -2.], joints=[3., 1., .8, 2.3])
    path = heading_connection(a, b, horizontal_resolution_m=.01)
    assert len(path) == 4
    np.testing.assert_array_equal(path[[0, -1]], [a, b])
    for first, second in zip(path[:-1], path[1:]):
        delta = second[:3]-first[:3]
        if np.linalg.norm(delta) > 1e-10:
            np.testing.assert_array_equal(first[3:7], second[3:7])
            forward = Rotation.from_quat(first[[4, 5, 6, 3]]).apply([1., 0., 0.])
            assert np.dot(forward[:2], delta[:2]) > 0
        else:
            np.testing.assert_array_equal(first[7:], second[7:])


def test_corner_reversal_and_vertical_motion_have_explicit_checked_turns():
    a = configuration([0., 0., -2.], yaw=.6)
    points = [a, configuration([1., 0., -2.]), configuration([0., 0., -2.]),
              configuration([0., 0., -3.], yaw=.2)]
    path = compile_heading_path(points, horizontal_resolution_m=.01)
    np.testing.assert_array_equal(path[[0, -1]], np.array(points)[[0, -1]])
    for first, second in zip(path[:-1], path[1:]):
        delta = second[:2]-first[:2]
        if np.linalg.norm(delta) > 1e-10:
            forward = Rotation.from_quat(first[[4, 5, 6, 3]]).apply([1., 0., 0.])
            assert np.dot(forward[:2], delta) > 0
    # The vertical edge has no horizontal bearing and preserves its departure
    # attitude during translation, before reaching the declared terminal pose.
    vertical = heading_connection(points[-2], points[-1], horizontal_resolution_m=.01)
    np.testing.assert_array_equal(vertical[0, 3:7], vertical[1, 3:7])


@pytest.mark.parametrize('mode', ['hold', 'goal', 'path_heading', 'free'])
def test_modes_preserve_task_endpoint_and_input_arrays(mode):
    a, b = configuration([0, 0, -2], .4), configuration([-.5, .3, -2.2], 1.2)
    before = np.array([a, b])
    path = heading_connection(a, b, mode, horizontal_resolution_m=.01)
    np.testing.assert_array_equal(path[[0, -1]], before)
    np.testing.assert_array_equal([a, b], before)
    if mode == 'hold':
        np.testing.assert_array_equal(path[1, 3:7], a[3:7])
    if mode == 'goal':
        np.testing.assert_array_equal(path[-2, 3:7], b[3:7])
    if mode == 'free':
        assert len(path) == 2


def test_pure_arm_zero_length_and_vehicle_only_samples_use_the_same_compiler():
    a = configuration([0, 0, -2], .6)
    b = a.copy(); b[8] += .2
    path = heading_connection(a, b, horizontal_resolution_m=.01)
    assert len(path) == 2
    zero = heading_connection(a, a, horizontal_resolution_m=.01)
    assert len(zero) == 2
    vehicle = heading_connection(a[:7], configuration([-1, 0, -2], .4)[:7], horizontal_resolution_m=.01)
    sampler = WholeBodyTrajectory.from_path(vehicle, limits(0))
    reference = sampler.sample(sampler.duration/2)
    assert reference.arm_position.shape == (0,)
    assert np.isfinite(reference.body_velocity).all()


def test_explicit_turn_sampler_has_consistent_angular_derivatives_and_declared_limits():
    path = heading_connection(configuration([0, 0, -2]), configuration([-1, 0, -2]), horizontal_resolution_m=.01)
    bound = limits()
    sampler = WholeBodyTrajectory.from_path(path, bound)
    # Both initial and terminal turns are represented and timed; no hidden
    # execution-time yaw change or angular-rate override is permitted.
    for t in np.linspace(.01, sampler.duration-.01, 121):
        h = 1e-5
        left, middle, right = [sampler.sample(t+dt) for dt in (-h, 0, h)]
        angular = (Rotation.from_quat(left.vehicle_pose[[4, 5, 6, 3]]).inv()
                   * Rotation.from_quat(right.vehicle_pose[[4, 5, 6, 3]])).as_rotvec()/(2*h)*[1, -1, -1]
        np.testing.assert_allclose(middle.body_velocity[3:], angular, atol=1e-8)
        np.testing.assert_allclose(middle.body_acceleration,
            (right.body_velocity-left.body_velocity)/(2*h), atol=1e-8)
        assert np.all(np.abs(middle.body_velocity) <= bound.velocity_limits[:6]*(1.+1e-8))
        assert np.all(np.abs(middle.body_acceleration) <= bound.acceleration_limits[:6]*(1.+1e-8))


@pytest.mark.parametrize('mode', ['unknown', None, 1])
def test_invalid_modes_are_rejected(mode):
    with pytest.raises(ValueError, match='Heading mode'):
        heading_connection(configuration([0, 0, -2]), configuration([1, 0, -2]), mode, horizontal_resolution_m=.01)


@pytest.mark.parametrize('horizontal', [0., .000246, .01])
def test_vertical_travel_does_not_invent_bearing_from_unresolved_horizontal_motion(horizontal):
    a = configuration([0., 0., -2.], yaw=.7)
    b = configuration([-horizontal, 0., -2.3995], yaw=.7, joints=[3.1, .8, .4, 2.1])
    path = heading_connection(a, b, horizontal_resolution_m=.01)
    assert len(path) == 2
    np.testing.assert_array_equal(path, [a, b])
    sampler = WholeBodyTrajectory.from_path(path, limits())
    for t in np.linspace(0., sampler.duration, 31):
        sample = sampler.sample(t)
        np.testing.assert_allclose(sample.body_velocity[3:], 0., atol=1e-12)
    np.testing.assert_array_equal(sampler.configurations[-1], b)


def test_resolved_horizontal_travel_above_configured_precision_still_faces_motion():
    a = configuration([0., 0., -2.], yaw=.7)
    b = configuration([-.010001, 0., -2.3995], yaw=.7)
    path = heading_connection(a, b, horizontal_resolution_m=.01)
    assert len(path) == 4
    for first, second in zip(path[:-1], path[1:]):
        displacement = second[:3]-first[:3]
        if np.linalg.norm(displacement) > .01:
            forward = Rotation.from_quat(first[[4, 5, 6, 3]]).apply([1., 0., 0.])
            assert np.dot(forward[:2], displacement[:2]) > 0.
    np.testing.assert_array_equal(path[[0, -1]], [a, b])


def test_unresolved_bearing_does_not_remove_declared_terminal_attitude():
    a, b = configuration([0., 0., -2.], .7), configuration([-.000246, 0., -2.4], .2)
    path = heading_connection(a, b, horizontal_resolution_m=.01)
    assert len(path) == 3
    np.testing.assert_array_equal(path[1, :3], b[:3])
    np.testing.assert_array_equal(path[1, 3:7], a[3:7])
    np.testing.assert_array_equal(path[-1], b)


@pytest.mark.parametrize('resolution', [None, True, 0., -.01, np.nan, np.inf])
def test_invalid_heading_resolution_is_rejected(resolution):
    with pytest.raises(ValueError, match='resolution'):
        heading_connection(configuration([0., 0., -2.]), configuration([0., 0., -2.4]),
                           horizontal_resolution_m=resolution)
