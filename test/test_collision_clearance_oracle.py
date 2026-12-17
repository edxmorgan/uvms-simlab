"""Conservative query evidence stays with the captured collision scene."""
from fractions import Fraction
from itertools import product
from types import SimpleNamespace as NS

import fcl
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from bringup.collision_geometry import (
    box_distance_lower, collision_geometry, collision_mesh_asset,
    enclosing_sphere, transformed_bounds,
)
from simlab.motion_planning.whole_body_model import WholeBodyCollisionScene


def q(z=.3):
    return np.array([0., 0., z, 1., 0., 0., 0.])


def make_scene(*, half=(.1, .1, .1), bounds=True, self_pair=False, obstacle=True):
    def poses(configuration):
        first = np.eye(4)
        first[:3, 3] = configuration[:3]
        result = {'body': first}
        if self_pair:
            second = first.copy()
            second[0, 3] += .3
            result['tip'] = second
        return result, {'body': 0, 'tip': 2}, set()
    model = NS(request=NS(robot_prefix='robot_1_', start=NS(vehicle_pose=q(), arm_position=[])),
               swept_links=set(), link_transforms=poses)
    geometry = fcl.Box(*(2*np.asarray(half)))
    robot = []
    for frame in ('body', 'tip') if self_pair else ('body',):
        body = dict(frame=frame, owner='robot_1_', geom=geometry)
        if bounds:
            body['local_bounds'] = np.array([-np.asarray(half), half])
        robot.append(body)
    # The plane is an original triangle surface, not an alternate proxy world.
    mesh = fcl.BVHModel()
    mesh.beginModel(4, 2)
    mesh.addSubModel(np.array([[-5., -5., 0.], [5., -5., 0.], [5., 5., 0.], [-5., 5., 0.]]),
                     np.array([[0, 1, 2], [0, 2, 3]]))
    mesh.endModel()
    environment = [dict(geom=mesh, captured_transform=(np.eye(3), np.zeros(3)),
                        # A conservative large parent box models terrain whose
                        # distant relief prevents whole-object box rejection.
                        local_bounds=np.array([[-5., -5., -5.], [5., 5., 5.]]))] if obstacle else []
    world = NS(env_xyz_bounds=(-10., 10., -10., 10., -10., 10.),
               bodies_robot=robot, bodies_env=environment, bodies_dynamic=[])
    return WholeBodyCollisionScene(model, world, 'captured'), world


def test_native_proxy_proves_far_clear_without_exact_distance():
    scene, _ = make_scene()
    assert scene.is_valid(q(2.))
    assert scene.query_counts['proxy']
    assert not scene.query_counts['distance']


def test_proxy_overlap_retains_clear_slender_mesh_via_exact_fallback():
    scene, _ = make_scene(half=(1., .01, .01))
    assert scene.is_valid(q(.2))
    assert scene.query_counts['overlap'] and scene.query_counts['distance']
    assert not scene.is_valid(q(.005))


def test_unknown_local_bounds_use_exact_geometry_and_cannot_certify_sweep():
    scene, _ = make_scene(bounds=False)
    assert scene.is_valid(q(.3))
    assert scene.query_counts['distance'] and not scene.query_counts['proxy']
    assert np.isinf(scene.link_radii['body'])
    assert not scene.clearance_exceeds_interval(q(.3), {'body': np.inf})
    assert not scene.is_valid(q(.05))


def test_interval_uses_displacement_without_turning_clear_anchor_into_collision():
    scene, _ = make_scene()
    assert scene.clearance_exceeds_interval(q(), {'body': .1})
    assert not scene.clearance_exceeds_interval(q(), {'body': .25})
    assert scene.is_valid(q())
    with pytest.raises(ValueError, match='nonnegative'):
        scene.clearance_exceeds_interval(q(), {'body': -1.})
    with pytest.raises(ValueError, match='nonnegative'):
        scene.clearance_exceeds_interval(q(), {'body': np.nan})


def test_self_interval_checks_positive_relative_clearance():
    scene, _ = make_scene(self_pair=True, obstacle=False)
    assert scene.is_valid(q())
    assert scene.clearance_exceeds_interval(q(), {'body': .5, 'tip': .5},
                                           {('body', 'tip'): .05})
    assert not scene.clearance_exceeds_interval(q(), {'body': .5, 'tip': .5},
                                               {('body', 'tip'): .11})
    assert scene.is_valid(q())


def test_captured_environment_transform_is_detached_from_descriptor_mutation():
    scene, world = make_scene()
    world.bodies_env[0]['captured_transform'][1][2] = .3
    world.bodies_env[0]['local_bounds'][:] = 100.
    assert scene.is_valid(q())
    assert not scene.is_valid(q(.05))


@pytest.mark.parametrize('angle', [0., .3, 1.7])
@pytest.mark.parametrize('scale', [1e-6, 1., 1e8])
def test_outward_transform_bounds_enclose_exact_rational_corners(angle, scale):
    rotation = Rotation.from_euler('xyz', [angle, -.4, .7]).as_matrix()
    translation = np.array([3., -2., .01])*scale
    bounds = np.array([[-.03, -.04, -.05], [.08, .02, .07]])*scale
    actual = transformed_bounds(bounds, rotation, translation)
    for bits in product((0, 1), repeat=3):
        corner = [bounds[bits[j], j] for j in range(3)]
        for i in range(3):
            exact = Fraction(float(translation[i]))
            exact += sum((Fraction(float(rotation[i, j]))*Fraction(float(corner[j]))
                          for j in range(3)), Fraction(0))
            assert Fraction(float(actual[0, i])) <= exact <= Fraction(float(actual[1, i]))
    center, radius = enclosing_sphere(actual)
    for bits in product((0, 1), repeat=3):
        squared = sum((Fraction(float(actual[bits[j], j]))-Fraction(float(center[j])))**2
                      for j in range(3))
        assert Fraction(float(radius))**2 >= squared


def test_box_separation_lower_bound_does_not_round_an_exact_margin_pair_clear():
    first_lower, first_upper = np.array([-.04]*3), np.array([.04]*3)
    second_lower, second_upper = np.array([-.04, -.04, .05]), np.array([.04, .04, .08])
    lower = float(box_distance_lower(first_lower, first_upper, second_lower, second_upper))
    exact_gap = Fraction(float(second_lower[2]))-Fraction(float(first_upper[2]))
    assert Fraction(lower) <= exact_gap
    assert lower <= .01


def test_consumers_share_one_immutable_origin_transformed_mesh_asset(tmp_path):
    import trimesh
    from simlab.utils.meshes import fcl_bvh_from_mesh
    path = tmp_path/'source.stl'
    trimesh.creation.box(extents=[.2, .3, .4]).export(path)
    asset = collision_mesh_asset(str(path), (1., 1., 1.))
    geometry, _ = collision_geometry(4, (), str(path), (1., 1., 1.))
    assert geometry is asset.geometry
    assert fcl_bvh_from_mesh(str(path))[0] is geometry
    shifted = collision_mesh_asset(str(path), (1., 1., 1.), (0., 0., .4), (2., 0., 0.))
    assert shifted.geometry is not asset.geometry
    assert shifted.bounds[0, 0] > 1.
    for array in (asset.vertices, asset.faces, asset.bounds):
        assert not array.flags.writeable
    with pytest.raises(ValueError):
        asset.bounds[:] = 0.


@pytest.mark.parametrize('kind,dimensions', [
    (2, (.1, .3, .7)), (2, (1e-160, 3e-160, 7e-160)),
    (3, (.1, .7)), (3, (1e-160, 7e-160)),
])
def test_primitive_radius_encloses_exact_represented_dimensions(kind, dimensions):
    _, radius = collision_geometry(kind, dimensions, '', ())
    values = [Fraction(value) for value in dimensions]
    squared = (sum(value*value/4 for value in values) if kind == 2
               else values[0]*values[0]+values[1]*values[1]/4)
    assert Fraction(radius)*Fraction(radius) >= squared
