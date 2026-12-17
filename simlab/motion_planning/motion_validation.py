"""Source-curve motion validation against one captured collision scene.

Explicit sampled and swept collision policies share source kinematic validation.
Only swept mode certifies continuous collision clearance; sampled mode checks
full-link states at bounded geometric spacing. The caller owns the deadline
and exact primitive.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from bringup.collision_geometry import upper_norm, upper_product, upper_sum

from simlab.motion_planning.whole_body import vehicle_tilt


SAMPLED_TRANSLATION_RESOLUTION_M = .01
SAMPLED_ANGULAR_RESOLUTION_RAD = .025


def interpolate_configuration(a, b, fraction):
    rotation = Rotation.from_quat(a[[4, 5, 6, 3]])
    relative = (rotation.inv()*Rotation.from_quat(b[[4, 5, 6, 3]])).as_rotvec()
    result = a+(b-a)*fraction
    result[3:7] = (rotation*Rotation.from_rotvec(fraction*relative)).as_quat()[[3, 0, 1, 2]]
    return result


def edge_within_tilt(a, b, maximum, *, rotation_vector=None):
    """Exact upright-cone extrema along the selected SO(3) geodesic."""
    first = Rotation.from_quat(a[[4, 5, 6, 3]])
    phi = ((first.inv()*Rotation.from_quat(b[[4, 5, 6, 3]])).as_rotvec()
           if rotation_vector is None else np.asarray(rotation_vector, float))
    if phi.shape != (3,) or not np.isfinite(phi).all():
        raise ValueError('Tilt validation requires a finite rotation vector')
    if rotation_vector is not None:
        actual_end = (first*Rotation.from_rotvec(phi)).as_quat()[[3, 0, 1, 2]]
        if abs(np.dot(actual_end, b[3:7])) < 1.-1e-10:
            return False
    angle = np.linalg.norm(phi)
    if angle < 1e-12:
        return vehicle_tilt(a[3:7]) <= maximum+1e-9
    axis, row = phi/angle, first.as_matrix()[2]
    constant = (row@axis)*axis[2]
    cosine = row[2]-constant
    sine = row@np.cross(axis, [0., 0., 1.])
    phases = [0., angle]
    root = np.arctan2(sine, cosine)
    phases.extend(root+k*np.pi for k in range(-1, 3) if 0 < root+k*np.pi < angle)
    minimum = min(constant+cosine*np.cos(t)+sine*np.sin(t) for t in phases)
    return minimum >= np.cos(maximum)-1e-10


def validate_swept_edge(model, scene, start, end, check_budget, *, curve=None,
                        segment_index=0, state_valid=None, max_vehicle_tilt,
                        position_bounds, position_constraint=None):
    """Validate a chord or an exact source task-curve segment adaptively.

    ``state_valid`` may reject an anchor but never certifies an interval. The
    scene's threshold query and source/model point-sweep bounds provide that
    certificate. Exhaustion is unfinished validation, not a collision result.
    Existing source-bound/tilt numerical tolerances are retained; the collision
    scene alone owns clearance thresholds and their numerical handling.
    """
    return _validate_edge(model, scene, start, end, check_budget, curve=curve,
        segment_index=segment_index, state_valid=state_valid,
        max_vehicle_tilt=max_vehicle_tilt, position_bounds=position_bounds,
        position_constraint=position_constraint, sampled=False)


def validate_sampled_edge(model, scene, start, end, check_budget, *, curve=None,
                          segment_index=0, state_valid=None, max_vehicle_tilt,
                          position_bounds, position_constraint=None):
    """Check exact-curve collision samples, without a swept-clearance claim.

    Source derivative enclosures bound spacing by 10 mm vehicle translation,
    0.025 rad vehicle rotation and 0.025 rad per arm joint. Kinematic bounds,
    tilt and the convex tool-position region retain continuous validation.
    Collision clearance between checked states is intentionally unproven.
    """
    return _validate_edge(model, scene, start, end, check_budget, curve=curve,
        segment_index=segment_index, state_valid=state_valid,
        max_vehicle_tilt=max_vehicle_tilt, position_bounds=position_bounds,
        position_constraint=position_constraint, sampled=True)


def _validate_edge(model, scene, start, end, check_budget, *, curve,
                   segment_index, state_valid, max_vehicle_tilt,
                   position_bounds, position_constraint, sampled):
    if not sampled and not callable(getattr(scene, 'clearance_exceeds_interval', None)):
        raise ValueError('Collision scene cannot certify swept motion')
    if not sampled and not callable(getattr(model, 'collision_motion_bounds', None)):
        raise ValueError('Model cannot supply source-owned collision motion bounds')
    start, end = np.asarray(start, float), np.asarray(end, float)
    bounds = np.asarray(position_bounds, float)
    if (start.ndim != 1 or end.shape != start.shape or len(start) < 8
            or not np.isfinite(np.r_[start, end]).all()
            or bounds.shape != (len(start)-4, 2)):
        raise ValueError('Swept-motion endpoints/bounds are invalid')
    def collision_state_valid(configuration):
        return scene.is_valid(configuration) if state_valid is None else state_valid(configuration)

    def point_admissible(configuration, *, include_scene=False):
        position = np.r_[configuration[:3], configuration[7:]]
        return (np.isfinite(configuration).all()
            and np.all(position >= bounds[:, 0]) and np.all(position <= bounds[:, 1])
            and vehicle_tilt(configuration[3:7]) <= max_vehicle_tilt+1e-9
            and (not include_scene or (collision_state_valid(configuration) if sampled
                                      else state_valid is None or state_valid(configuration))))

    for point in (start, end):
        check_budget()
        if not point_admissible(point, include_scene=True):
            return False
    position_box = None
    geodesic = curve is None or curve.vehicle_rotation_is_geodesic(segment_index)
    if curve is None:
        if position_constraint is not None:
            raise ValueError('A tool-position region requires an exact source task curve')
        phi = (Rotation.from_quat(start[[4, 5, 6, 3]]).inv()
               *Rotation.from_quat(end[[4, 5, 6, 3]])).as_rotvec()
        chord_envelope = np.r_[np.abs(end[:3]-start[:3]), np.abs(phi),
                               np.abs(end[7:]-start[7:])]
        position_box = np.column_stack((np.minimum(start[:3], end[:3]),
                                        np.maximum(start[:3], end[:3])))
    else:
        arm_bounds = getattr(curve, 'arm_position_bounds', None)
        if callable(arm_bounds):
            enclosure = np.asarray(arm_bounds(segment_index), float)
            if (enclosure.shape != bounds[3:].shape or not np.isfinite(enclosure).all()
                    or np.any(enclosure[:, 0] > enclosure[:, 1])):
                raise ValueError('Source curve has invalid joint-position enclosure')
            if (np.any(enclosure[:, 0] < bounds[3:, 0])
                    or np.any(enclosure[:, 1] > bounds[3:, 1])):
                return False
        higher = np.asarray(curve.path_derivative_bounds(segment_index)[1], float)
        if higher.shape != (len(start)-1,) or not np.isfinite(higher).all() or np.any(higher < 0):
            raise ValueError('Source curve has no finite collision derivative enclosure')
        position_box = curve.constant_arm_position_bounds(segment_index)
        if geodesic:
            _, tangent = curve.path_tangent_at(segment_index, 0.)
            phi = np.asarray(tangent)[3:6]*[1., -1., -1.]
        if position_constraint is not None:
            nodes = curve.task_nodes[segment_index:segment_index+2]
            if not all(position_constraint.contains(point[:3]) for point in nodes):
                return False
    if geodesic and not edge_within_tilt(start, end, max_vehicle_tilt, rotation_vector=phi):
        return False
    if position_box is not None and (np.any(position_box[:, 0] < bounds[:3, 0]-1e-12)
            or np.any(position_box[:, 1] > bounds[:3, 1]+1e-12)):
        return False
    intervals = [(0., 1.)]
    while intervals:
        check_budget()
        # Keep native source calls and cancellation checks bounded. Subdivision
        # reuses the original curve and progress, never fits another path.
        work = [intervals.pop() for _ in range(min(32, len(intervals)))]
        centers = np.array([.5*(left+right) for left, right in work])
        if curve is None:
            configurations = [interpolate_configuration(start, end, value) for value in centers]
            tangents = [None]*len(work)
        else:
            values, derivatives = curve.path_tangent_at(segment_index, centers[None, :])
            configurations, tangents = np.asarray(values).T, np.asarray(derivatives).T
        check_budget()
        for (left, right), middle, configuration, tangent in zip(work, centers, configurations, tangents):
            check_budget()
            if not point_admissible(configuration):
                return False
            half = .5*(right-left)
            envelope = chord_envelope if curve is None else np.array([
                upper_sum((abs(value), upper_product(bound, half)))
                for value, bound in zip(tangent, higher)])
            radius = upper_product(upper_norm(envelope[:3]), half)
            inside_position = (position_box is not None or
                (np.all(configuration[:3]-radius >= bounds[:3, 0]-1e-12)
                 and np.all(configuration[:3]+radius <= bounds[:3, 1]+1e-12)))
            inside_tilt = geodesic or upper_sum((vehicle_tilt(configuration[3:7]),
                upper_product(upper_norm(envelope[3:6]), half))) <= max_vehicle_tilt+1e-9
            if sampled:
                if not collision_state_valid(configuration):
                    return False
                width = right-left
                spacing_bounded = (
                    upper_product(upper_norm(envelope[:3]), width) <= SAMPLED_TRANSLATION_RESOLUTION_M
                    and upper_product(upper_norm(envelope[3:6]), width) <= SAMPLED_ANGULAR_RESOLUTION_RAD
                    and all(upper_product(value, width) <= SAMPLED_ANGULAR_RESOLUTION_RAD for value in envelope[6:]))
                if inside_position and inside_tilt and spacing_bounded:
                    continue
            else:
                environment, relative = model.collision_motion_bounds(envelope, half, scene.link_radii)
                if inside_position and inside_tilt and scene.clearance_exceeds_interval(
                        configuration, environment, self_displacements=relative):
                    continue
            if middle == left or middle == right:
                raise ValueError('Motion interval could not be certified at floating-point resolution')
            # An unproved enclosure is not an obstacle witness. The point-state
            # predicate establishes a collision only if it rejects the anchor.
            if not sampled and not collision_state_valid(configuration):
                return False
            intervals.extend(((left, middle), (middle, right)))
    return True
