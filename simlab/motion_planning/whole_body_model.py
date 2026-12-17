"""Adapters to source-generated kinematics/dynamics and captured FCL geometry.

No dynamics equations or controller laws are duplicated here. Fixed link
transforms come from the same URDF as the collision geometry; the four moving
arm link transforms come from Floating-KinDyn's existing FK export.
"""
from pathlib import Path
from copy import deepcopy
from dataclasses import dataclass
import xml.etree.ElementTree as ET
from types import MappingProxyType

import casadi as ca
import fcl
import numpy as np
from scipy.spatial.transform import Rotation
from bringup.collision_geometry import (upper_norm, enclosing_sphere,
    transformed_bounds, box_distance_lower)

from simlab.controller_profiles import arm_model_configuration
from simlab.dynamics_profiles import NominalModel
from simlab.motion_planning.kinematics.forward import load_forward_kinematics
from simlab.motion_planning.kinematics.inverse.whole_body import EndpointIK
from simlab.motion_planning.whole_body import WholeBodyReference


@dataclass(frozen=True)
class SourceJoint:
    name: str
    parent: str
    child: str
    kind: str
    origin: tuple
    axis: tuple | None
    mimic: tuple | None


@dataclass(frozen=True)
class WholeBodySourceAssets:
    """Launch-owned source exports and immutable URDF records, never live state."""
    description: str
    fk: object
    arm_inverse: object
    vehicle_inverse: object
    geometry: object
    joints: tuple
    task_curve: object = None
    task_curve_radius: float = 0.
    link_lengths: tuple = ()

    @classmethod
    def load(cls, resource_directory, description, exports=None):
        directory = Path(resource_directory)
        joints = []
        for joint in ET.fromstring(description).findall('joint'):
            origin, axis, mimic = joint.find('origin'), joint.find('axis'), joint.find('mimic')
            xyz = np.fromstring(origin.get('xyz', '0 0 0') if origin is not None else '0 0 0', sep=' ')
            rpy = np.fromstring(origin.get('rpy', '0 0 0') if origin is not None else '0 0 0', sep=' ')
            matrix = np.eye(4)
            matrix[:3, :3] = Rotation.from_euler('xyz', rpy).as_matrix()
            matrix[:3, 3] = xyz
            joints.append(SourceJoint(joint.get('name'), joint.find('parent').get('link'),
                joint.find('child').get('link'), joint.get('type'), tuple(map(tuple, matrix)),
                None if axis is None else tuple(np.fromstring(axis.get('xyz'), sep=' ')),
                None if mimic is None else (mimic.get('joint'), float(mimic.get('multiplier', 1.)),
                                            float(mimic.get('offset', 0.)))))
        geometry = exports.geometry if exports is not None else MappingProxyType({key: tuple(map(tuple, value)) if np.asarray(value).ndim == 2
                                     else tuple(value)
                                     for key, value in arm_model_configuration(directory).items()
                                     if key in ('base_pose', 'tip_offset', 'joint_limits')})
        from simlab.motion_planning.trajectory_generators.task_curve import (
            load_task_curve_assets, prepare_task_curve_evaluators)
        curve = exports.task_curve if exports is not None else load_task_curve_assets(str(directory)).task_curve
        prepare_task_curve_evaluators(curve)
        if exports is not None:
            curve_radius = exports.task_curve_radius
        else:
            pose = np.array([0.,0.,0.,1.,0.,0.,0.])
            curve_radius = float(curve(0., pose, pose, np.zeros(4), np.zeros(4),
                geometry['base_pose'], geometry['tip_offset'],0.)[4])
            if not np.isfinite(curve_radius) or curve_radius <= 0:
                raise ValueError('Source task curve has invalid chain bounds')
        fk = exports.fk if exports is not None else load_forward_kinematics(directory)
        if exports is not None:
            lengths = exports.link_lengths
        else:
            # These are the canonical source's consecutive revolute-joint
            # origins, including the actual source mounting. Their separations
            # are fixed serial-chain lengths (source robot.py:T_pj @ R_axis).
            # The j-th origin is on joint j's axis, so its own rotation does
            # not move that origin. No URDF moving-chain reconstruction occurs.
            origins = fk(np.zeros(4), geometry['base_pose'], np.zeros(6), np.zeros(6))
            previous, lengths = np.zeros(3), []
            for output in origins[:4]:
                point = np.asarray(output, float).ravel()[:3]
                lengths.append(float(upper_norm(point-previous)))
                previous = point
            lengths = tuple(lengths)
            if len(lengths) != 4 or not np.isfinite(lengths).all():
                raise ValueError('Source collision chain lengths are invalid')
        return cls(description, fk,
            exports.arm_inverse if exports is not None else ca.Function.load(str(directory/'model_functions/planning/arm_inverse_dynamics.casadi')),
            exports.vehicle_inverse if exports is not None else ca.Function.load(str(directory/'model_functions/planning/vehicle_inverse_dynamics.casadi')),
            geometry, tuple(joints), curve, curve_radius, lengths)


def pose_matrix(pose):
    result = np.eye(4)
    result[:3, :3] = Rotation.from_quat(np.asarray(pose)[[4, 5, 6, 3]]).as_matrix()
    result[:3, 3] = pose[:3]
    return result


def task_reference_poses(reference, fk, mounting, tip):
    """World poses from the canonical execution sample and source FK."""
    vehicle = np.asarray(reference.vehicle_pose, float)
    rpy = Rotation.from_quat(vehicle[[4, 5, 6, 3]]).as_euler('xyz')
    tool = np.asarray(fk(reference.arm_position, mounting,
                         np.r_[vehicle[:3], rpy], tip)[-1], float).reshape(7)
    return vehicle, tool


def task_path_samples(sampler, fk, mounting, tip, *, check_budget=None):
    """Read-only display samples; retain every geometric vertex and endpoint."""
    count = min(201, max(2, int(np.ceil(sampler.duration / .1)) + 1))
    times = np.unique(np.r_[sampler.times, np.linspace(0., sampler.duration, count)])
    poses = []
    for t in times:
        if check_budget is not None:
            check_budget()
        poses.append(task_reference_poses(sampler.sample(t), fk, mounting, tip))
    return (np.array([vehicle[:3] for vehicle, _ in poses]),
            np.array([tool[:3] for _, tool in poses]))


class WholeBodyModel:
    """One request-local copy of the exported uncoupled nominal model."""

    effort_batch_size = 64

    def __init__(self, resource_directory, request, description, *, fixed_joint_positions,
                 fixed_link_transforms=None, assets=None, endpoint_ik=None):
        self.resource_directory = Path(resource_directory).resolve()
        assets = assets or WholeBodySourceAssets.load(resource_directory, description)
        if assets.description != description:
            raise ValueError('Prepared source assets differ from the scene description')
        self.request = request
        self.assets = assets
        self.nominal = NominalModel.from_profile(request.model_profile)
        self.fk = assets.fk
        self.endpoint_ik = endpoint_ik if endpoint_ik is not None else EndpointIK(resource_directory)
        self._endpoint_report = {}
        self.arm_inverse = assets.arm_inverse
        self.vehicle_inverse = assets.vehicle_inverse
        self._effort_maps = {}
        geometry = assets.geometry
        self.mount, self.tip = np.array(geometry['base_pose']), np.array(geometry['tip_offset'])
        self.arm_bounds = np.asarray(geometry['joint_limits'], float)
        profile_mount = np.asarray(request.model_profile['manipulator']['base_pose'])
        # Existing physical profiles round mounting angles to five decimals.
        if not np.allclose(self.mount, profile_mount, atol=1e-5, rtol=0):
            raise ValueError('Nominal dynamics mount differs from source FK geometry')
        self.allocation = np.asarray(request.model_profile['vehicle']['thrust_configuration_matrix'], float).reshape(6, 8)
        if not np.isfinite(self.allocation).all() or np.linalg.matrix_rank(self.allocation) != 6:
            raise ValueError('Whole-body adapter requires a finite rank-six thruster allocation')
        # Match the current plant's fixed pseudoinverse allocator, rather than
        # certifying a different allocation that execution would never issue.
        self.allocator = np.linalg.pinv(self.allocation)
        self.root = request.robot_prefix+'base_link'
        self.joints = []
        self.joint_children = {}
        fixed_link_transforms = fixed_link_transforms or {}
        xml_joints = {joint.name: joint for joint in assets.joints}
        parents = {joint.parent for joint in xml_joints.values()}
        # Unplanned continuous leaf joints are rotors. Their collision proxies
        # enclose the full rotational sweep, rather than freezing a blade angle.
        self.swept_links = {joint.child for name, joint in xml_joints.items()
            if name not in request.joint_names and joint.kind == 'continuous'
            and joint.child not in parents}

        def frozen_position(name, visiting=()):
            if name in visiting:
                raise ValueError('Cycle in URDF mimic joints')
            if name in fixed_joint_positions:
                return float(fixed_joint_positions[name])
            mimic = xml_joints[name].mimic
            if mimic is not None:
                return mimic[1]*frozen_position(mimic[0], visiting+(name,))+mimic[2]
            raise ValueError(f'Unplanned moving joint requires a captured position: {name}')

        for joint in xml_joints.values():
            parent, child = joint.parent, joint.child
            transform = np.array(joint.origin)
            name = joint.name
            if name not in request.joint_names and joint.kind != 'fixed':
                if not child.startswith(request.robot_prefix):
                    continue
                if name in fixed_link_transforms:
                    transform = np.asarray(fixed_link_transforms[name], float)
                    if (transform.shape != (4, 4) or not np.isfinite(transform).all()
                            or not np.allclose(transform[3], [0, 0, 0, 1])):
                        raise ValueError('Invalid captured auxiliary-link transform')
                    self.joints.append((name, parent, child, transform))
                    self.joint_children[name] = child
                    continue
                axis = np.array(joint.axis, float)
                position = frozen_position(name)
                if not np.isfinite(position) or np.linalg.norm(axis) < 1e-12:
                    raise ValueError('Invalid captured joint position or axis')
                axis /= np.linalg.norm(axis)
                motion = np.eye(4)
                if joint.kind == 'prismatic':
                    motion[:3, 3] = axis*position
                elif joint.kind in ('revolute', 'continuous'):
                    motion[:3, :3] = Rotation.from_rotvec(axis*position).as_matrix()
                else:
                    raise ValueError(f'Unsupported unplanned joint type: {name}')
                transform = transform@motion
            self.joints.append((name, parent, child, transform))
            self.joint_children[name] = child
        if len(request.joint_names) != 4 or any(name not in self.joint_children for name in request.joint_names):
            raise ValueError('Source model requires four declared arm joints in exported order')
        parents = {child: parent for _, parent, child, _ in self.joints}
        def depth(name):
            current, seen = self.joint_children[name], set()
            while current != self.root:
                if current in seen or current not in parents:
                    raise ValueError('Arm joint is not a descendant of the vehicle base')
                seen.add(current)
                current = parents[current]
            return len(seen)
        if tuple(sorted(request.joint_names, key=depth)) != request.joint_names:
            raise ValueError('Arm joint order differs from the exported kinematic chain')
        # The rigid tree and exemptions belong to the captured request, not a
        # collision sample. Compile its order once; keep the original matrix
        # multiplication order when evaluating moving configurations.
        self._fixed_link_operations = []
        groups = {self.root: self.root,
                  **{self.joint_children[name]: self.joint_children[name] for name in request.joint_names}}
        pending, adjacent = list(self.joints), set()
        while pending:
            remaining = []
            for name, parent, child, transform in pending:
                if parent not in groups:
                    remaining.append((name, parent, child, transform))
                elif name in request.joint_names:
                    adjacent.add(frozenset((groups[parent], groups[child])))
                else:
                    groups[child] = groups[parent]
                    self._fixed_link_operations.append((parent, child, transform))
            if len(remaining) == len(pending):
                break
            pending = remaining
        self._link_groups = MappingProxyType(groups)
        self._adjacent_groups = frozenset(adjacent)
        self.actuator_names = tuple(f'{request.robot_prefix}thruster_{i}' for i in range(1, 9))+request.joint_names

    def validate_request(self, request):
        # Diagnostics belong to this planning attempt, even when it rejects
        # before invoking the launch-owned numerical solver.
        self._endpoint_report = {}
        if request.model_revision != self.request.model_revision:
            raise ValueError('Nominal model snapshot changed')
        if request.limits.actuator_names != self.actuator_names:
            raise ValueError('Actuator bounds must name eight thrusters followed by the declared arm joints')
        if request.joint_names != self.request.joint_names:
            raise ValueError('Arm joint order changed')
        bounds = request.limits.position_bounds[3:]
        if np.any(bounds[:, 0] < self.arm_bounds[:, 0]) or np.any(bounds[:, 1] > self.arm_bounds[:, 1]):
            raise ValueError('Requested arm bounds exceed the source model limits')

    def _forward(self, configuration):
        pose = np.r_[configuration[:3], Rotation.from_quat(configuration[[4, 5, 6, 3]]).as_euler('xyz')]
        return [np.asarray(value, float).ravel() for value in
                self.fk(configuration[7:], self.mount, pose, self.tip)]

    @property
    def endpoint_report(self):
        """Detached diagnostics from this request's endpoint solve, if invoked."""
        return deepcopy(self._endpoint_report)

    def tool_pose(self, configuration):
        return self._forward(configuration)[-1]

    def goal_configurations(self, request):
        """Source optimization jointly allocates arm/base motion; no fixed-arm shortcut."""
        bounds = request.limits.position_bounds[3:]
        start, goal, limits = request.start, request.goal_tool_pose, request.limits
        pose = np.r_[start.vehicle_pose[:3], Rotation.from_quat(start.vehicle_pose[[4,5,6,3]]).as_euler('xyz')]
        def admit(configuration):
            hold = WholeBodyReference(configuration[:7], np.zeros(6), np.zeros(6),
                                      configuration[7:], np.zeros(4), np.zeros(4))
            if not self.effort_feasible(hold, limits):
                return False, 'nominal static actuator limit'
            check = getattr(self, 'endpoint_candidate_filter', None)
            if check is not None and not check(configuration):
                return False, 'captured endpoint collision or bounds'
            return True, ''
        try:
            candidates = self.endpoint_ik.solve(start.arm_position, pose, goal[:3],
                Rotation.from_quat(goal[[4,5,6,3]]).as_matrix(), self.mount, self.tip,
                bounds[:, 0], bounds[:, 1], request.position_tolerance, request.orientation_tolerance,
                vehicle_bounds=limits.position_bounds[:3], max_vehicle_tilt=limits.reference_vehicle_tilt,
                motion_scales=np.r_[limits.velocity_limits[:3], limits.velocity_limits[6:],
                                    np.min(limits.velocity_limits[3:6])],
                vehicle_heading=request.vehicle_heading, base_align_weight=request.base_align_weight,
                motion_weights=request.motion_weights, time_budget=min(self.endpoint_ik.time_budget, request.time_limit*.25), return_all=True,
                candidate_filter=admit)
        finally:
            self._endpoint_report = deepcopy(self.endpoint_ik.last_report)
        for vehicle, arm, _ in candidates:
            configuration = np.r_[vehicle[:3], Rotation.from_euler('xyz', vehicle[3:]).as_quat()[[3,0,1,2]], arm]
            yield configuration

    def link_transforms(self, configuration):
        forward = self._forward(configuration)
        transforms = {self.root: pose_matrix(configuration[:7])}
        for name, pose in zip(self.request.joint_names, forward[:4]):
            child = self.joint_children[name]
            transforms[child] = pose_matrix(pose)
        for parent, child, transform in self._fixed_link_operations:
            transforms[child] = transforms[parent]@transform
        return transforms, self._link_groups, self._adjacent_groups

    def collision_motion_bounds(self, envelope, half_width, link_radii):
        """Bound every collision point's sweep using the canonical source chain.

        The first two envelope blocks bound translation and rotation speed in
        one path-progress parameter; only their norms enter this bound. Active
        joint poses/reaches remain source-owned. URDF records contribute only
        already-captured rigid descendants, never a second moving-chain model.
        Self bounds cancel the common vehicle and upstream serial-chain motion.
        """
        from bringup.collision_geometry import upper_product, upper_sum
        envelope = np.asarray(envelope, float)
        half_width = float(half_width)
        if (envelope.shape != (6+len(self.request.joint_names),)
                or not np.isfinite(envelope).all() or np.any(envelope < 0)
                or not np.isfinite(half_width) or half_width < 0):
            raise ValueError('Collision motion bounds require a finite nonnegative envelope')
        lengths = np.asarray(self.assets.link_lengths, float)
        if (lengths.shape != (len(self.request.joint_names),)
                or not np.isfinite(lengths).all() or np.any(lengths < 0)):
            raise ValueError('Collision motion bounds require canonical source chain reaches')
        if not hasattr(self, '_collision_bound_frames'):
            indices = {self.root: -1}
            indices.update({self.joint_children[name]: index
                            for index, name in enumerate(self.request.joint_names)})
            reaches = {frame: 0. for frame in indices}
            for parent, child, transform in self._fixed_link_operations:
                reaches[child] = upper_sum((reaches[parent], upper_norm(transform[:3, 3])))
            self._collision_bound_frames = (indices, reaches)
        indices, reaches = self._collision_bound_frames
        linear, angular = upper_norm(envelope[:3]), upper_norm(envelope[3:6])
        frames = {}
        for frame, radius in link_radii.items():
            radius = float(radius)
            if np.isnan(radius) or radius < 0 or frame not in self._link_groups:
                raise ValueError('Collision link has no valid source-bound geometry')
            index = indices[self._link_groups[frame]]
            rigid = upper_sum((reaches[frame], radius))
            base_reach = upper_sum((*lengths[:index+1], rigid))
            joint_reaches = tuple(upper_sum((*lengths[joint+1:index+1], rigid))
                                  for joint in range(index+1))
            speed = upper_sum((linear, upper_product(base_reach, angular),
                *(upper_product(reach, value)
                  for reach, value in zip(joint_reaches, envelope[6:7+index]))))
            frames[frame] = (index, joint_reaches, upper_product(half_width, speed))
        environment = {frame: values[2] for frame, values in frames.items()}
        relative = {}
        ordered = sorted(frames)
        for slot, first in enumerate(ordered):
            for second in ordered[slot+1:]:
                a, b = frames[first], frames[second]
                shallower, deeper = (a, b) if a[0] <= b[0] else (b, a)
                speed = upper_sum(upper_product(deeper[1][joint], envelope[6+joint])
                    for joint in range(shallower[0]+1, deeper[0]+1))
                relative[(first, second)] = upper_product(half_width, speed)
        return environment, relative

    def effort_feasible(self, reference, limits):
        return bool(self.effort_feasible_many([reference], limits)[0])

    def effort_feasible_many(self, references, limits):
        """Apply actuator limits to the unchanged source-owned effort matrix."""
        effort = self.actuator_efforts_many(references)
        return (np.isfinite(effort).all(axis=1)
                & np.all(effort >= limits.effort_bounds[:, 0], axis=1)
                & np.all(effort <= limits.effort_bounds[:, 1], axis=1))

    def actuator_efforts_many(self, references):
        """Return allocated thruster forces and arm torques from source exports.

        Rows follow references; columns follow the request actuator ordering.
        Raw nonfinite outputs are retained so feasibility and diagnostics use
        the same evidence. The existing bounded native-batch limit applies.
        """
        count = len(references)
        if count == 0:
            return np.empty((0, len(self.request.limits.actuator_names)), dtype=float)
        if count > self.effort_batch_size:
            raise ValueError('Actuator validation batch exceeds the model batch size')
        if count not in self._effort_maps:
            self._effort_maps[count] = (self.vehicle_inverse.map(count), self.arm_inverse.map(count))
        vehicle_inverse, arm_inverse = self._effort_maps[count]
        values = {name: np.stack([getattr(reference, name) for reference in references])
                  for name in WholeBodyReference.__dataclass_fields__}
        pose = values['vehicle_pose']
        # World NWU/FLU -> NED/FRD, solely at the existing export boundary.
        flip = np.diag([1., -1., -1.])
        rotation = Rotation.from_quat(pose[:, [4, 5, 6, 3]]).as_matrix()
        ned = np.column_stack((pose[:, :3]@flip,
            Rotation.from_matrix(flip@rotation@flip).as_euler('xyz')))
        def repeated(value):
            return np.repeat(np.asarray(value).reshape(-1, 1), count, axis=1)
        wrench = np.asarray(vehicle_inverse(ned.T, values['body_velocity'].T,
            values['body_acceleration'].T, repeated(self.nominal.vehicle_baseline),
            repeated(self.nominal.current_velocity)), float)
        torque = np.asarray(arm_inverse(values['arm_position'].T, values['arm_velocity'].T,
            values['arm_acceleration'].T, repeated(self.nominal.arm_baseline)), float)
        return np.vstack((self.allocator@wrench, torque)).T

    def effort_failure(self, reference, limits):
        """Describe timed and stationary efforts at one failed configuration.

        Static violations describe this stationary hold only. They do not prove
        that every motion through the configuration is actuator-infeasible.
        Both references use the same nominal source model and allocator.
        """
        hold = WholeBodyReference(reference.vehicle_pose, np.zeros(6), np.zeros(6),
            reference.arm_position, np.zeros_like(reference.arm_velocity),
            np.zeros_like(reference.arm_acceleration))
        timed, static = self.actuator_efforts_many([reference, hold])

        def safe(value):
            return float(value) if np.isfinite(value) else None

        def violations(efforts):
            return [dict(actuator_index=index, actuator_name=name,
                         effort=safe(value), bounds=[safe(lower), safe(upper)],
                         finite=bool(np.isfinite(value)))
                for index, (name, value, (lower, upper)) in enumerate(zip(
                    limits.actuator_names, efforts, limits.effort_bounds))
                if not np.isfinite(value) or value < lower or value > upper]

        return dict(actuator_names=list(limits.actuator_names),
                    timed_efforts=[safe(value) for value in timed],
                    static_efforts=[safe(value) for value in static],
                    timed_violations=violations(timed),
                    static_violations=violations(static),
                    static_configuration_only=True)



class WholeBodyCollisionScene:
    """One detached full-link threshold oracle for states and swept intervals.

    Canonical geometry is shared. Captured transforms, conservative bounds and
    native query scratch objects belong to this request only. A proxy can prove
    separation; proxy overlap always reaches the original geometry predicate.
    """

    time_dependent = False

    def __init__(self, model, world, scene_revision, *, margin=.01, dynamic_world=None,
                 environment_transforms=None):
        if not np.isfinite(margin) or margin < 0:
            raise ValueError('Collision margin must be finite and nonnegative')
        self.model, self.revision, self.margin = model, scene_revision, float(margin)
        self.bounds = np.array(world.env_xyz_bounds, float, copy=True).reshape(3, 2)
        self.bounds.setflags(write=False)
        if world.bodies_dynamic:
            if dynamic_world is None:
                raise ValueError('Dynamic obstacle metadata is required for the collision snapshot')
            error = dynamic_world.availability_error(exclude_owner=model.request.robot_prefix)
            if error:
                raise ValueError(error)
            for obstacle in dynamic_world.obstacles.values():
                if obstacle.owner_robot == model.request.robot_prefix:
                    continue
                if (not obstacle.velocity_valid or np.any(np.abs(obstacle.linear_velocity_world) > 1e-9)
                        or np.any(np.abs(obstacle.angular_velocity_world) > 1e-9)):
                    raise ValueError('Whole-body geometric adapter currently requires stationary obstacles')
        self.robot = []
        self.robot_geometry = []
        self._local_bounds = {}
        radii = {}
        for body in world.bodies_robot:
            if body.get('owner') != model.request.robot_prefix:
                continue
            geometry, bounds = body['geom'], body.get('local_bounds')
            if body['frame'] in model.swept_links:
                if bounds is None:
                    raise ValueError('Rotor sweep requires source mesh bounds')
                radius = float(upper_norm(np.max(np.abs(bounds), axis=0)))
                geometry = fcl.Sphere(radius)
                bounds = np.array([[-radius]*3, [radius]*3])
            self.robot_geometry.append(geometry)
            obj = fcl.CollisionObject(geometry)
            self.robot.append((body['frame'], obj))
            if bounds is not None:
                self._remember_bounds(obj, bounds)
                radius = float(upper_norm(np.max(np.abs(self._local_bounds[id(obj)]), axis=0)))
            else:
                radius = np.inf
            radii[body['frame']] = max(radii.get(body['frame'], 0.), radius)
        self.link_radii = MappingProxyType(radii)
        if not self.robot:
            raise ValueError('Whole-body robot collision geometry is unavailable')
        _, groups, adjacent = model.link_transforms(np.r_[model.request.start.vehicle_pose,
                                                        model.request.start.arm_position])
        self.self_pairs = np.array([(i, j) for i, (a, _) in enumerate(self.robot)
            for j, (b, _) in enumerate(self.robot) if i < j
            and groups[a] != groups[b] and frozenset((groups[a], groups[b])) not in adjacent],
            dtype=int).reshape(-1, 2)
        self._known_robot = np.array([index for index, (_, obj) in enumerate(self.robot)
                                      if id(obj) in self._local_bounds], dtype=int)
        self._robot_bounds = np.array([self._local_bounds[id(self.robot[index][1])]
                                       for index in self._known_robot]).reshape(-1, 2, 3)
        self.obstacles = []
        obstacle_boxes = []
        for body in world.bodies_env+world.bodies_dynamic:
            if body.get('owner') == model.request.robot_prefix:
                continue
            captured = body.get('captured_transform')
            if captured is None and environment_transforms is not None and body.get('frame') in environment_transforms:
                captured = environment_transforms[body['frame']]
            if captured is None:
                obj = body['fcl_obj']
                captured = obj.getRotation(), obj.getTranslation()
            rotation, translation = map(np.asarray, captured)
            if (rotation.shape != (3, 3) or translation.shape != (3,)
                    or not np.isfinite(rotation).all() or not np.isfinite(translation).all()
                    or not np.allclose(rotation.T@rotation, np.eye(3), atol=1e-9, rtol=0.)
                    or np.linalg.det(rotation) <= 0):
                raise ValueError('Collision snapshot requires finite rigid transforms')
            clone = fcl.CollisionObject(body['geom'], fcl.Transform(rotation, translation))
            self.obstacles.append(clone)
            if body.get('local_bounds') is not None:
                self._remember_bounds(clone, body['local_bounds'])
                obstacle_boxes.append(self._world_bounds(clone))
            else:
                obstacle_boxes.append(np.array([[-np.inf]*3, [np.inf]*3]))
        self.obstacles = tuple(self.obstacles)
        self._obstacle_boxes = np.asarray(obstacle_boxes).reshape(-1, 2, 3)
        self._obstacle_boxes.setflags(write=False)
        self._collision_request = fcl.CollisionRequest()
        self._distance_request = fcl.DistanceRequest()
        # One reusable native proxy per robot geometry; thresholds never create
        # an unbounded radius cache or mutate a shared geometry asset.
        self._proxies = [None]*len(self.robot)
        self.query_counts = dict(proxy=0, overlap=0, distance=0)
        self.last_collision = None

    def _remember_bounds(self, obj, bounds):
        local = np.array(bounds, dtype=float, copy=True)
        if local.shape != (2, 3) or not np.isfinite(local).all() or np.any(local[0] > local[1]):
            raise ValueError('Collision geometry requires finite ordered local bounds')
        local.setflags(write=False)
        self._local_bounds[id(obj)] = local

    def _world_bounds(self, obj):
        return transformed_bounds(self._local_bounds[id(obj)], obj.getRotation(), obj.getTranslation())

    def validate_request(self, request):
        if request.scene_revision != self.revision:
            raise ValueError('Collision scene revision changed')
        if request.frame_id != self.model.request.frame_id:
            raise ValueError('Collision world frame differs from request')
        if (np.any(request.limits.position_bounds[:3, 0] < self.bounds[:, 0])
                or np.any(request.limits.position_bounds[:3, 1] > self.bounds[:, 1])):
            raise ValueError('Requested vehicle bounds exceed the collision world')

    def is_valid(self, configuration, time_from_start=0.):
        return self._query(configuration)

    def clearance_exceeds_interval(self, configuration, environment_displacements,
                                   self_displacements=None):
        """Certify a whole interval from per-link and relative surface sweeps.

        An infinite bound is explicitly uncertified, not a collision. Callers
        distinguish that case by checking the anchor state, then subdividing.
        """
        for frame in self.link_radii:
            value = environment_displacements[frame]
            if np.isnan(value) or value < 0:
                raise ValueError('Collision displacement bounds must be nonnegative')
        if self_displacements is not None:
            for i, j in self.self_pairs:
                pair = tuple(sorted((self.robot[i][0], self.robot[j][0])))
                value = self_displacements[pair]
                if np.isnan(value) or value < 0:
                    raise ValueError('Relative collision displacement bounds must be nonnegative')
        return self._query(configuration, environment_displacements, self_displacements)

    @staticmethod
    def _threshold(margin, displacement):
        return margin if displacement == 0 else float(np.nextafter(margin+displacement, np.inf))

    def _clear(self, index, other, threshold, box):
        if not np.isfinite(threshold):
            return False
        obj = self.robot[index][1]
        if threshold > 0 and np.isfinite(box).all():
            center, radius = enclosing_sphere(box)
            radius = self._threshold(float(radius), threshold)
            if np.isfinite(radius):
                proxy = self._proxies[index]
                if proxy is None or proxy[0] != radius:
                    proxy = (radius, fcl.CollisionObject(fcl.Sphere(radius)))
                    self._proxies[index] = proxy
                proxy[1].setTransform(fcl.Transform(center))
                self.query_counts['proxy'] += 1
                if not fcl.collide(proxy[1], other, self._collision_request, fcl.CollisionResult()):
                    return True
        self.query_counts['overlap'] += 1
        if fcl.collide(obj, other, self._collision_request, fcl.CollisionResult()):
            return False
        if threshold == 0:
            return True
        self.query_counts['distance'] += 1
        distance = fcl.distance(obj, other, self._distance_request, fcl.DistanceResult())
        return bool(np.isfinite(distance) and distance > threshold)

    def _query(self, configuration, environment_displacements=None, self_displacements=None):
        transforms, _, _ = self.model.link_transforms(configuration)
        rotations, translations = [], []
        for frame, obj in self.robot:
            if frame not in transforms:
                raise ValueError(f'Source FK cannot position collision link {frame}')
            transform = transforms[frame]
            if not np.isfinite(transform).all():
                raise ValueError('Source FK returned nonfinite collision transforms')
            obj.setTransform(fcl.Transform(transform[:3, :3], transform[:3, 3]))
            rotations.append(obj.getRotation())
            translations.append(obj.getTranslation())
        boxes = np.empty((len(self.robot), 2, 3))
        boxes[:, 0] = -np.inf
        boxes[:, 1] = np.inf
        if len(self._known_robot):
            boxes[self._known_robot] = transformed_bounds(self._robot_bounds,
                np.asarray(rotations)[self._known_robot], np.asarray(translations)[self._known_robot])
        self.last_collision = None
        displacements = (np.zeros(len(self.robot)) if environment_displacements is None else
                         np.array([environment_displacements[frame] for frame, _ in self.robot]))
        if not np.isfinite(displacements).all():
            return False
        thresholds = np.array([self._threshold(self.margin, value) for value in displacements])
        for index in self._known_robot:
            if (not np.isfinite(thresholds[index])
                    or boxes[index, 0, 2] <= np.nextafter(self.bounds[2, 0]+thresholds[index], np.inf)):
                self.last_collision = (self.robot[index][0], 'floor')
                return False
        separation = box_distance_lower(boxes[:, None, 0], boxes[:, None, 1],
            self._obstacle_boxes[None, :, 0], self._obstacle_boxes[None, :, 1])
        for i, j in np.argwhere(~(separation > thresholds[:, None])):
            if not self._clear(i, self.obstacles[j], thresholds[i], boxes[i]):
                self.last_collision = (self.robot[i][0], 'environment')
                return False
        first, second = self.self_pairs.T
        separation = box_distance_lower(boxes[first, 0], boxes[first, 1], boxes[second, 0], boxes[second, 1])
        for pair_index, (i, j) in enumerate(self.self_pairs):
            if self_displacements is None:
                threshold = self._threshold(float(displacements[i]), float(displacements[j]))
            else:
                key = tuple(sorted((self.robot[i][0], self.robot[j][0])))
                threshold = self_displacements[key]
            if separation[pair_index] > threshold:
                continue
            if not self._clear(i, self.robot[j][1], threshold, boxes[i]):
                self.last_collision = (self.robot[i][0], self.robot[j][0])
                return False
        return True
