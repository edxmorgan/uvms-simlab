"""Swept clearance catches between-sample collisions on the retained primitive."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from simlab.motion_planning.motion_validation import (
    validate_swept_edge, interpolate_configuration, upper_norm, upper_product, upper_sum)
from test_whole_body_rrt import physical_model, make_scene


class RigidPointModel:
    def collision_motion_bounds(self, envelope, half_width, link_radii):
        displacement = upper_product(half_width, upper_sum((upper_norm(envelope[:3]),
            upper_product(link_radii['link'], upper_norm(envelope[3:6])))))
        return {'link': displacement}, {}


class RigidPointScene:
    def __init__(self, center, radius=2.):
        self.center = np.asarray(center)
        self.radius = radius
        self.link_radii = {'link': radius}
        self.interval_queries = 0
        self.state_queries = 0

    def clearance(self, q):
        point = q[:3]+Rotation.from_quat(q[[4, 5, 6, 3]]).apply([self.radius, 0., 0.])
        return np.linalg.norm(point-self.center)-.0002

    def is_valid(self, q):
        self.state_queries += 1
        return self.clearance(q) > .01

    def clearance_exceeds_interval(self, q, environment_displacements, self_displacements=None):
        self.interval_queries += 1
        return self.clearance(q) > .01+environment_displacements['link']


def state(yaw=0.):
    return np.r_[[0., 0., -2.], Rotation.from_euler('z', yaw).as_quat()[[3, 0, 1, 2]],
                 [3.1, .7, .4, 2.1]]


BOUNDS = np.array([[-10., 10.]]*3+[[0., 6.]]*4)


def test_swept_validator_detects_obstacle_between_old_angular_samples():
    first, last = state(), state(.1)
    obstacle = first[:3]+Rotation.from_euler('z', .0125).apply([2., 0., 0.])
    scene = RigidPointScene(obstacle)
    # The previous .025-radian grid skips this narrow collision completely.
    assert all(scene.is_valid(interpolate_configuration(first, last, u))
               for u in np.linspace(0., 1., 5))
    assert not validate_swept_edge(RigidPointModel(), scene, first, last, lambda: None,
        max_vehicle_tilt=.17, position_bounds=BOUNDS)


def test_far_clear_motion_certifies_whole_interval_without_dense_sampling():
    first, last = state(), state(2.)
    last[:3] += [4., 1., 0.]
    scene = RigidPointScene([100., 100., 100.])
    assert validate_swept_edge(RigidPointModel(), scene, first, last, lambda: None,
        max_vehicle_tilt=.17, position_bounds=BOUNDS)
    assert scene.interval_queries == 1
    # No duplicate point-state collision query is needed for an admitted interval.
    assert scene.state_queries == 0


def test_budget_exhaustion_is_unfinished_validation_not_collision():
    class UncertifiedScene(RigidPointScene):
        def clearance_exceeds_interval(self, *args, **kwargs):
            return False
    scene = UncertifiedScene([100., 100., 100.])
    calls = 0
    def budget():
        nonlocal calls
        calls += 1
        if calls == 12:
            raise ValueError('request deadline exceeded')
    with pytest.raises(ValueError, match='deadline exceeded'):
        validate_swept_edge(RigidPointModel(), scene, state(), state(.1), budget,
            max_vehicle_tilt=.17, position_bounds=BOUNDS)


def test_scene_without_motion_certificate_is_not_discretely_accepted():
    with pytest.raises(ValueError, match='cannot certify swept'):
        validate_swept_edge(RigidPointModel(), SimpleNamespace(is_valid=lambda _: True),
            state(), state(.1), lambda: None, max_vehicle_tilt=.17, position_bounds=BOUNDS)


def test_self_contact_between_clear_states_uses_relative_sweep_certificate():
    class SelfModel:
        def collision_motion_bounds(self, envelope, half_width, link_radii):
            relative = upper_product(2., upper_product(envelope[6], half_width))
            return {'moving': relative, 'fixed': 0.}, {('fixed', 'moving'): relative}

    class SelfScene:
        link_radii = {'moving': 2., 'fixed': .0001}

        def clearance(self, q):
            moving = Rotation.from_euler('z', q[7]).apply([2., 0., 0.])
            fixed = Rotation.from_euler('z', .0125).apply([2., 0., 0.])
            return np.linalg.norm(moving-fixed)-.0002

        def is_valid(self, q):
            return self.clearance(q) > 0.

        def clearance_exceeds_interval(self, q, environment_displacements, self_displacements=None):
            return self.clearance(q) > self_displacements[('fixed', 'moving')]

    first, last = state(), state()
    first[7], last[7] = 0., .1
    scene = SelfScene()
    assert all(scene.is_valid(interpolate_configuration(first, last, u))
               for u in np.linspace(0., 1., 5))
    assert not validate_swept_edge(SelfModel(), scene, first, last, lambda: None,
        max_vehicle_tilt=.17, position_bounds=BOUNDS)


def test_source_bounds_cancel_common_body_motion_for_self_pairs(physical_model):
    model, request, description = physical_model
    scene, _ = make_scene(model, request, description)
    body_only = np.r_[[1., 2., 3., .3, .2, .1], np.zeros(4)]
    environment, relative = model.collision_motion_bounds(body_only, .5, scene.link_radii)
    assert all(value > 0 for value in environment.values())
    assert relative and all(value == 0 for value in relative.values())
    arm_only = np.r_[np.zeros(6), [.1, .2, .3, .4]]
    _, moving_relative = model.collision_motion_bounds(arm_only, .5, scene.link_radii)
    assert any(value > 0 for value in moving_relative.values())


@pytest.mark.parametrize('guide', ['tool', 'vehicle'])
def test_actual_source_curve_point_sweeps_fit_derived_link_bounds(physical_model, guide):
    from simlab.motion_planning.trajectory_generators.task_curve import TaskCurveTrajectory
    model, request, description = physical_model
    scene, _ = make_scene(model, request, description)
    first = np.r_[request.start.vehicle_pose, request.start.arm_position]
    tool = model.tool_pose(first)
    target = tool.copy()
    target[:3] += [.04, -.02, -.01]
    target[3:7] = (Rotation.from_euler('z', .08)
        *Rotation.from_quat(tool[[4, 5, 6, 3]])).as_quat()[[3, 0, 1, 2]]
    curve = TaskCurveTrajectory.from_states(tool, first[7:], target,
        first[7:]+[.02, .08, .08, .03], model.assets,
        durations=[1.], orientation_modes=[guide])
    middle, tangent = curve.path_tangent_at(0, .5)
    envelope = np.abs(tangent)+curve.path_derivative_bounds(0)[1]*.5
    environment, _ = model.collision_motion_bounds(envelope, .5, scene.link_radii)
    anchor, _, _ = model.link_transforms(middle)
    for progress in np.linspace(0., 1., 31):
        transforms, _, _ = model.link_transforms(curve.configuration_at(0, progress))
        for frame, radius in scene.link_radii.items():
            a, b = anchor[frame], transforms[frame]
            angle = (Rotation.from_matrix(a[:3, :3]).inv()
                     *Rotation.from_matrix(b[:3, :3])).magnitude()
            actual_rigid_displacement_bound = (np.linalg.norm(a[:3, 3]-b[:3, 3])
                                               +2*radius*np.sin(angle/2))
            assert actual_rigid_displacement_bound <= environment[frame]


def test_source_serial_origin_lengths_are_fixed_under_joint_motion(physical_model):
    model, request, _ = physical_model
    lengths = np.asarray(model.assets.link_lengths)
    assert lengths.shape == (4,)
    for shift in (np.zeros(4), [.2, -.1, .3, -.2], [-.5, .4, -.2, .6]):
        q = np.r_[request.start.vehicle_pose, request.start.arm_position+shift]
        q[:7] = [0., 0., 0., 1., 0., 0., 0.]
        origins = [np.asarray(value)[:3] for value in model._forward(q)[:4]]
        measured = np.linalg.norm(np.diff(np.vstack(([0., 0., 0.], origins)), axis=0), axis=1)
        np.testing.assert_allclose(measured, lengths, atol=2e-16, rtol=2e-15)


def test_relative_source_sweep_bounds_cover_self_pair_motion(physical_model):
    model, request, description = physical_model
    scene, _ = make_scene(model, request, description)
    first = np.r_[request.start.vehicle_pose, request.start.arm_position]
    last = first.copy()
    last[:3] += [1., -.4, -.1]
    last[3:7] = Rotation.from_euler('z', 1.2).as_quat()[[3, 0, 1, 2]]
    last[7:] += [.2, -.1, .15, -.2]
    middle = interpolate_configuration(first, last, .5)
    envelope = np.r_[np.abs(last[:3]-first[:3]), [0., 0., 1.2], np.abs(last[7:]-first[7:])]
    _, relative = model.collision_motion_bounds(envelope, .5, scene.link_radii)
    anchor, groups, _ = model.link_transforms(middle)
    order = {model.root: -1, **{model.joint_children[name]: slot
                              for slot, name in enumerate(request.joint_names)}}
    for progress in np.linspace(0., 1., 21):
        transforms, _, _ = model.link_transforms(interpolate_configuration(first, last, progress))
        for (first_frame, second_frame), bound in relative.items():
            if order[groups[first_frame]] > order[groups[second_frame]]:
                first_frame, second_frame = second_frame, first_frame
            a = np.linalg.inv(anchor[first_frame])@anchor[second_frame]
            b = np.linalg.inv(transforms[first_frame])@transforms[second_frame]
            angle = (Rotation.from_matrix(a[:3, :3]).inv()
                     *Rotation.from_matrix(b[:3, :3])).magnitude()
            sweep = np.linalg.norm(a[:3, 3]-b[:3, 3])+2*scene.link_radii[second_frame]*np.sin(angle/2)
            # Floating FK roundoff is not motion of rigidly co-moving bodies.
            assert sweep <= bound+2e-15


class SampleOnlyScene:
    """No swept oracle or collision radii: sampled mode needs neither."""
    def __init__(self, predicate=lambda _: True):
        self.predicate = predicate
        self.states = []

    def is_valid(self, configuration):
        self.states.append(configuration.copy())
        return self.predicate(configuration)

    def clearance_exceeds_interval(self, *args, **kwargs):
        pytest.fail('Sampled mode invoked continuous clearance')


class NoSweepModel:
    def collision_motion_bounds(self, *args, **kwargs):
        pytest.fail('Sampled mode requested per-link sweep bounds')


def test_sampled_mode_uses_full_link_states_with_bounded_geometric_spacing():
    from simlab.motion_planning.motion_validation import validate_sampled_edge
    first, last = state(), state(.12)
    last[:3] += [.08, .04, 0.]
    last[7:] += [.12, .02, .03, .01]
    scene = SampleOnlyScene()
    assert validate_sampled_edge(NoSweepModel(), scene, first, last, lambda: None,
        max_vehicle_tilt=.17, position_bounds=BOUNDS)
    assert any(np.array_equal(q, first) for q in scene.states)
    assert any(np.array_equal(q, last) for q in scene.states)
    ordered = sorted(scene.states, key=lambda q: q[0])
    for a, b in zip(ordered[:-1], ordered[1:]):
        assert np.linalg.norm(b[:3]-a[:3]) <= .01
        assert np.max(np.abs(b[7:]-a[7:])) <= .025
        assert (Rotation.from_quat(a[[4, 5, 6, 3]]).inv()
            * Rotation.from_quat(b[[4, 5, 6, 3]])).magnitude() <= .025


def test_sampled_mode_detects_collision_at_anchor_and_endpoints():
    from simlab.motion_planning.motion_validation import validate_sampled_edge
    first, last = state(), state()
    last[0] = .04
    for blocked in (0., .02, .04):
        scene = SampleOnlyScene(lambda q: abs(q[0]-blocked) > 1e-8)
        assert not validate_sampled_edge(NoSweepModel(), scene, first, last, lambda: None,
            max_vehicle_tilt=.17, position_bounds=BOUNDS)


def test_sampled_mode_does_not_claim_between_sample_clearance():
    from simlab.motion_planning.motion_validation import validate_sampled_edge
    first, last = state(), state()
    last[0] = .01
    scene = SampleOnlyScene(lambda q: abs(q[0]-.0037) > 1e-5)
    assert validate_sampled_edge(NoSweepModel(), scene, first, last, lambda: None,
        max_vehicle_tilt=.17, position_bounds=BOUNDS)
    hidden = first.copy()
    hidden[0] = .0037
    assert not scene.is_valid(hidden)
    assert 'unproven' in validate_sampled_edge.__doc__


@pytest.mark.parametrize('reason', ['request deadline exceeded', 'request cancelled'])
def test_sampled_mode_propagates_budget_and_cancellation(reason):
    from simlab.motion_planning.motion_validation import validate_sampled_edge
    calls = 0
    def budget():
        nonlocal calls
        calls += 1
        if calls == 8:
            raise ValueError(reason)
    with pytest.raises(ValueError, match=reason):
        validate_sampled_edge(NoSweepModel(), SampleOnlyScene(), state(), state(1.), budget,
            max_vehicle_tilt=.17, position_bounds=BOUNDS)


def test_sampled_mode_retains_continuous_tilt_validation():
    from simlab.motion_planning.motion_validation import validate_sampled_edge
    first, last = state(), state()
    last[3:7] = Rotation.from_euler('x', .3).as_quat()[[3, 0, 1, 2]]
    assert not validate_sampled_edge(NoSweepModel(), SampleOnlyScene(), first, last,
        lambda: None, max_vehicle_tilt=.17, position_bounds=BOUNDS)


@pytest.mark.parametrize('guide', ['tool', 'vehicle'])
def test_sampled_mode_checks_original_source_curve_without_link_sweeps(physical_model, guide):
    from simlab.motion_planning.motion_validation import validate_sampled_edge
    from simlab.motion_planning.trajectory_generators.task_curve import TaskCurveTrajectory
    model, request, _ = physical_model
    first = np.r_[request.start.vehicle_pose, request.start.arm_position]
    tool = model.tool_pose(first)
    target = tool.copy()
    target[:3] += [.04, -.02, -.01]
    target[3:7] = (Rotation.from_euler('z', .08)
        * Rotation.from_quat(tool[[4, 5, 6, 3]])).as_quat()[[3, 0, 1, 2]]
    curve = TaskCurveTrajectory.from_states(tool, first[7:], target,
        first[7:]+[.02, .08, .08, .03], model.assets,
        durations=[1.], orientation_modes=[guide])
    scene = SampleOnlyScene()
    assert validate_sampled_edge(NoSweepModel(), scene,
        curve.configuration_at(0, 0.), curve.configuration_at(0, 1.), lambda: None,
        curve=curve, max_vehicle_tilt=.17, position_bounds=BOUNDS)
    # Arm progress is affine, so it identifies the exact retained source point.
    for q in scene.states:
        progress = np.clip((q[7]-first[7])/.02, 0., 1.)
        np.testing.assert_allclose(q, curve.configuration_at(0, progress), atol=2e-14)
