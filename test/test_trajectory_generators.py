import numpy as np
import pytest

from simlab.motion_planning.trajectory_generators import (
    RuckigVehicleTrajectoryGenerator,
    vehicle_trajectory_generator_class,
    visible_vehicle_trajectory_generator_names,
)
from simlab.motion_planning.trajectory_generators.base import VehicleTrajectoryGeneratorTemplate


def test_ruckig_vehicle_trajectory_generator_is_registered():
    assert vehicle_trajectory_generator_class("ruckig") is RuckigVehicleTrajectoryGenerator
    assert "ruckig" in visible_vehicle_trajectory_generator_names()
    assert issubclass(RuckigVehicleTrajectoryGenerator, VehicleTrajectoryGeneratorTemplate)


def test_unknown_vehicle_trajectory_generator_reports_known_names():
    with pytest.raises(KeyError, match="Known vehicle trajectory generators: ruckig"):
        vehicle_trajectory_generator_class("does_not_exist")


def test_plugins_must_install_and_read_the_common_pose_timeline():
    # Implementing the old callback-count update API cannot make a plugin
    # eligible for the execution owner's pose/twist/acceleration contract.
    methods = {name: (lambda self, *args, **kwargs: None) for name in (
        'current_reference', 'preview_position', 'speed_bound', 'start_from_path', 'close', 'update')}
    legacy = type('OldStepDrivenPlugin', (VehicleTrajectoryGeneratorTemplate,), methods)
    with pytest.raises(TypeError, match='install_pose_calculation.*reference_at'):
        legacy()


@pytest.mark.parametrize('velocity', ([.3, .4, 0.], [-.2, 0., 0.]))
def test_ruckig_replan_preserves_measured_velocity(velocity):
    from unittest.mock import Mock
    generator = RuckigVehicleTrajectoryGenerator(Mock(), 3, .01, 100)
    generator.start_from_path([0., 0., -1.], [[0., 0., -1.], [1., 0., -1.]],
                              [1.]*3, [1.]*3, [1.]*3, current_velocity=velocity)
    np.testing.assert_allclose(generator.calculation_request()['current_velocity'], velocity)


def test_approximate_solution_is_not_returned_as_success():
    from types import SimpleNamespace
    from unittest.mock import Mock
    from simlab.motion_planning.planners.ompl import OmplPlanner
    node = SimpleNamespace(planner_world=Mock(), get_logger=lambda: Mock())
    node.planner_world.planning_start.side_effect = lambda xyz, bounds, tolerance: xyz
    node.planner_world.invalid_position_reason.return_value = ''
    node.planner_world.is_state_valid_xyz.return_value = True
    planner = OmplPlanner(node, env_bounds=(-2., 2., -2., 2., -2., 2.))
    planner.ss = Mock(wraps=planner.ss)
    planner.ss.solve.return_value = True  # OMPL approximate status is truthy too.
    planner.ss.haveExactSolutionPath.return_value = False
    result = planner.plan_se3_path([0., 0., 0.], [1., 0., 0., 0.],
                                  [1., 0., 0.], [1., 0., 0., 0.])
    assert not result.is_success
    assert 'approximate' in result.message
    planner.ss.getSolutionPath.assert_not_called()
    planner.ss.simplifySolution.assert_not_called()


def test_transferred_profiles_match_native_ruckig_including_braking():
    from ruckig import InputParameter, Trajectory, Ruckig
    from simlab.motion_planning.trajectory_generators.ruckig import encode_trajectory, sample_trajectory
    rng = np.random.default_rng(3)
    for _ in range(20):
        inp = InputParameter(3)
        inp.current_position = rng.normal(size=3).tolist()
        inp.current_velocity = rng.normal(size=3).tolist()
        inp.current_acceleration = rng.normal(size=3).tolist()
        inp.target_position = rng.normal(size=3).tolist()
        inp.max_velocity = inp.max_acceleration = inp.max_jerk = [1.] * 3
        trajectory = Trajectory(3)
        Ruckig(3, .01).calculate(inp, trajectory)
        transferred = encode_trajectory(trajectory)
        for elapsed in np.linspace(0., trajectory.duration + .1, 100):
            np.testing.assert_allclose(sample_trajectory(transferred, elapsed),
                                       trajectory.at_time(elapsed), rtol=0., atol=1e-12)


def test_prepared_generator_preview_does_not_advance_execution():
    from unittest.mock import Mock
    from ruckig import InputParameter, Trajectory, Ruckig
    from simlab.motion_planning.trajectory_generators.ruckig import encode_trajectory
    inp = InputParameter(3)
    inp.target_position = [1., 2., 3.]
    inp.max_velocity = inp.max_acceleration = inp.max_jerk = [1.] * 3
    trajectory = Trajectory(3)
    Ruckig(3, .01).calculate(inp, trajectory)
    generator = RuckigVehicleTrajectoryGenerator(Mock(), 3, .01, 100)
    generator.install_calculation(encode_trajectory(trajectory))
    # Pure preview tests supply an explicit captured execution time. Reading
    # coefficients never owns a fixed-step clock or performs calculation.
    generator.elapsed = .01
    for elapsed, position in generator.preview_samples(horizon=.5):
        np.testing.assert_allclose(position, trajectory.at_time(.01 + elapsed)[0], atol=1e-12)
    assert generator.elapsed == .01
    np.testing.assert_allclose(generator.current_reference(), trajectory.at_time(.01), atol=1e-12)


def test_resampled_15_waypoint_path_is_calculated_locally_under_one_second(monkeypatch):
    import time
    from unittest.mock import Mock
    import simlab.motion_planning.trajectory_generators.ruckig as module
    native = module.Ruckig
    calls = []
    class LocalOnly:
        def __init__(self, dofs, dt):
            self.otg = native(dofs, dt)
        def calculate(self, inp, trajectory):
            assert not inp.intermediate_positions  # Any waypoint would invoke the cloud.
            calls.append(inp.target_position)
            return self.otg.calculate(inp, trajectory)
    monkeypatch.setattr(module, 'Ruckig', LocalOnly)
    start = np.array([-2.4516342946321807, -.4820780440595218, 0.])
    goal = np.array([5.960464477539063e-8, 0., -.9738054275512695])
    generator = RuckigVehicleTrajectoryGenerator(Mock(), 3, .01, 100)
    generator.start_from_path(start, np.linspace(start, goal, 15), [.15,.15,.1], [.2]*3, [.5]*3)
    before = time.monotonic()
    result = module.calculate_trajectory(generator.calculation_request())
    assert time.monotonic()-before < 1.
    assert len(calls) == len(result['profiles']) == 1
    np.testing.assert_allclose(module.sample_trajectory(result, result['duration'])[0], goal, atol=1e-12)
    generator.install_calculation(module.calculate_trajectory(generator.calculation_request()))
    generator.elapsed = .01
    assert len(calls) == 2
    assert np.linalg.norm(generator.current_reference()[0]-start) > 0.


@pytest.mark.parametrize('points', [
    [[0.,0.,-1.], [.4,0.,-1.], [.4,.4,-1.], [.6,.4,-1.]],
    [[0.,0.,-1.], [.4,0.,-1.], [0.,0.,-1.]],
    [[0.,0.,-1.], [.4,.2,-1.1], [.3,.7,-1.4]],
])
def test_local_corner_segments_follow_path_with_continuous_velocity_and_acceleration(points):
    from unittest.mock import Mock
    from simlab.motion_planning.trajectory_generators.ruckig import calculate_trajectory, sample_trajectory
    g = RuckigVehicleTrajectoryGenerator(Mock(),3,.01,100)
    g.start_from_path(points[0], points, [.15]*3, [.2]*3, [.5]*3)
    data = calculate_trajectory(g.calculation_request())
    assert len(data['profiles']) == len(points)-1
    elapsed = 0.
    for index,end in enumerate(data['ends']):
        position, velocity, acceleration = sample_trajectory(data,end)
        np.testing.assert_allclose(position,points[index+1],atol=1e-12)
        np.testing.assert_allclose(velocity,[0.]*3,atol=1e-12)
        np.testing.assert_allclose(acceleration,[0.]*3,atol=1e-12)
        origin,delta = np.array(points[index]), np.subtract(points[index+1],points[index])
        for t in np.linspace(elapsed,end,101):
            p,v,a = map(np.asarray,sample_trajectory(data,t))
            np.testing.assert_allclose(np.cross(p-origin,delta),0.,atol=1e-12)
            assert np.all(np.abs(v) <= .15+1e-12)
            assert np.all(np.abs(a) <= .2+1e-12)
        left = sample_trajectory(data,max(0.,end-1e-8))
        right = sample_trajectory(data,min(data['duration'],end+1e-8))
        np.testing.assert_allclose(left,right,atol=1e-7)
        elapsed = end


def test_local_calculation_retains_initial_velocity_and_braking():
    from unittest.mock import Mock
    from simlab.motion_planning.trajectory_generators.ruckig import calculate_trajectory, sample_trajectory
    g=RuckigVehicleTrajectoryGenerator(Mock(),3,.01,100)
    velocity=[-.2,.1,0.]
    g.start_from_path([0.,0.,-1.],[[0.,0.,-1.],[.4,0.,-1.],[.4,.4,-1.]],
                      [.15]*3,[.2]*3,[.5]*3,current_velocity=velocity)
    data=calculate_trajectory(g.calculation_request())
    np.testing.assert_allclose(sample_trajectory(data,0.),([0.,0.,-1.],velocity,[0.]*3),atol=1e-12)
    np.testing.assert_allclose(sample_trajectory(data,data['duration']),
                               ([.4,.4,-1.],[0.]*3,[0.]*3),atol=1e-12)
