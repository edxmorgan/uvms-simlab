"""Observable motion economy and heading costs on exact issued trajectories."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from simlab.motion_planning.motion_cost import trajectory_cost, endpoint_cost_lower_bound
from simlab.motion_planning.trajectory_generators.whole_body import WholeBodyTrajectory
from simlab.motion_planning.whole_body import WholeBodyLimits


def limits():
    return WholeBodyLimits([[-10,10]]*3+[[0,6]]*4,
        [.15]*3+[.2]*3+[.3]*4, [.1]*3+[.2]*3+[.5]*4,
        tuple(f'actuator_{i}' for i in range(12)), [[-30,30]]*12,
        [1.]*10, max_vehicle_tilt=.1745).validate(4)


def configuration(xyz, yaw=0.):
    return np.r_[xyz,Rotation.from_euler('z',yaw).as_quat()[[3,0,1,2]],3.1,.7,.4,2.1]


def test_small_reverse_motion_remains_cheaper_than_departure_and_arrival_turns():
    start, goal = configuration([0.,0.,-2.]), configuration([-.088,0.,-2.])
    rotated = np.array([start, start, goal, goal])
    rotated[1:3,3:7] = Rotation.from_euler('z',np.pi).as_quat()[[3,0,1,2]]
    direct = WholeBodyTrajectory.from_path([start,goal], limits())
    turns = WholeBodyTrajectory.from_path(rotated, limits())
    cheap = trajectory_cost(direct,limits(),[4,1,4,1],heading_mode='path_heading')
    expensive = trajectory_cost(turns,limits(),[4,1,4,1],heading_mode='path_heading')
    assert cheap.total < expensive.total
    assert cheap.heading_loss == pytest.approx(.176)
    assert expensive.angular_length == pytest.approx(2*np.pi)


def test_accumulated_rotation_cannot_hide_inside_vertical_motion_time():
    start, goal = configuration([0.,0.,-7.5]), configuration([0.,0.,-.5])
    direct = WholeBodyTrajectory([start,goal],[87.5])
    loop = np.array([configuration([0.,0.,-7.5+7*step/4],step*np.pi/2)
                     for step in range(5)])
    spin = WholeBodyTrajectory(loop,[87.5/4]*4)
    ordinary = trajectory_cost(direct,limits(),[4,1,4,1],heading_mode='path_heading')
    extra = trajectory_cost(spin,limits(),[4,1,4,1],heading_mode='path_heading')
    assert extra.duration == ordinary.duration
    assert extra.motion-ordinary.motion == pytest.approx(2*(2*np.pi)/.2)
    assert extra.total > ordinary.total


def test_geometric_cost_is_retiming_and_quaternion_sign_invariant():
    a,b = configuration([0.,0.,-2.],.3),configuration([-.2,.1,-2.2],.6)
    original = WholeBodyTrajectory.from_path([a,b],limits())
    slower = WholeBodyTrajectory([a,b],original.durations*3)
    signed = np.array([a,b]); signed[:,3:7] *= -1
    negated = WholeBodyTrajectory(signed,original.durations)
    first, second, third = [trajectory_cost(item,limits(),[4,1,4,1],heading_mode='path_heading')
                            for item in (original,slower,negated)]
    assert second.motion == pytest.approx(first.motion)
    assert second.heading_loss == pytest.approx(first.heading_loss)
    assert third.total == pytest.approx(first.total)
    assert second.total-first.total == pytest.approx(slower.duration-original.duration)


def test_heading_is_a_declared_preference_separate_from_other_modes():
    curve = WholeBodyTrajectory.from_path([configuration([0.,0.,-2.]),
        configuration([-.2,0.,-2.])],limits())
    free = trajectory_cost(curve,limits(),[4,1,4,1],heading_mode='free')
    preference = trajectory_cost(curve,limits(),[4,1,4,1],heading_mode='path_heading',
                                 heading_preference_weight=2.)
    assert free.heading_penalty == 0.
    assert preference.total-free.total == pytest.approx(2*.4/.15)


def test_horizontal_heading_strength_does_not_depend_on_vertical_rate():
    curve = WholeBodyTrajectory.from_path([configuration([0.,0.,-2.]),
        configuration([-.2,0.,-2.])],limits())
    changed = replace(limits(),velocity_limits=[.15,.15,.01,.2,.2,.2,.3,.3,.3,.3])
    original, slower_vertical = [trajectory_cost(curve,item,[4,1,4,1],heading_mode='path_heading')
                                for item in (limits(),changed)]
    assert original.heading_penalty == pytest.approx(slower_vertical.heading_penalty)


def test_endpoint_priority_bound_never_replaces_complete_timing_score():
    rng = np.random.default_rng(8394)
    for _ in range(20):
        a = configuration(rng.uniform(-1,1,3),rng.uniform(-np.pi,np.pi))
        b = configuration(rng.uniform(-1,1,3),rng.uniform(-np.pi,np.pi))
        b[7:] += rng.uniform(-.3,.3,4)
        curve = WholeBodyTrajectory.from_path([a,b],limits())
        lower = endpoint_cost_lower_bound(a,b,limits(),[4,1,4,1])
        actual = trajectory_cost(curve,limits(),[4,1,4,1],heading_mode='path_heading')
        assert lower <= actual.total
