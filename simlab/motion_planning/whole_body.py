"""Whole-body planning inputs and samples, independent of ROS and solver choice.

Poses are world NWU XYZ + quaternion WXYZ. Vehicle velocity and acceleration
are body FRD twist and its body-coordinate derivative. Joint arrays use the
request's declared order. Limits and model data are snapshots of their owners.
"""
from dataclasses import dataclass, field
from typing import Any
import copy
import hashlib
import json
from pathlib import Path
from functools import lru_cache
import yaml

import numpy as np

DEFAULT_MOTION_WEIGHTS = (4., 1., 4., 1.)  # translation, arm, rotation, upright preference
DEFAULT_HEADING_PREFERENCE_WEIGHT = 1.


@lru_cache(maxsize=8)
def _whole_body_defaults_json(resource_directory):
    path = Path(resource_directory)/'planning_profiles/whole_body.yaml'
    values = yaml.safe_load(path.read_text())
    if values.get('schema_version') != 2:
        raise ValueError('Unsupported whole-body planning profile schema')
    values.setdefault('motion_weights', list(DEFAULT_MOTION_WEIGHTS))
    tolerance = values.get('posture_tolerance')
    if tolerance is None or not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError('Profile posture_tolerance must be finite and positive')
    branches = values.get('endpoint_search_branches')
    budget = values.get('endpoint_search_time_budget')
    if (isinstance(branches, bool) or not isinstance(branches, int) or branches < 1
            or budget is None or not np.isfinite(budget) or budget <= 0):
        raise ValueError('Profile endpoint search requires positive branches and time budget')
    return json.dumps(values, allow_nan=False)


def whole_body_defaults(resource_directory, *, joint_velocity=None):
    """One profile for endpoint selection and whole-body planning; owned copies."""
    values = json.loads(_whole_body_defaults_json(str(Path(resource_directory).resolve())))
    velocity = finite_array(values['velocity_limits'], (10,), 'profile velocity_limits').copy()
    if joint_velocity is not None:
        joints = finite_array(joint_velocity, (4,), 'joint velocity limits')
        if np.any(joints <= 0):
            raise ValueError('Joint velocity limits must be positive')
        velocity[6:] = np.minimum(velocity[6:], joints)
    values['velocity_limits'] = velocity.tolist()
    return values


def endpoint_policy_settings(resource_directory, *, joint_velocity=None):
    """Adapt the shared profile to the canonical source kernel input contract."""
    values = whole_body_defaults(resource_directory, joint_velocity=joint_velocity)
    velocity = np.asarray(values['velocity_limits'], float)
    return dict(max_vehicle_tilt=values['max_vehicle_tilt']-values['vehicle_tilt_tracking_margin'],
                motion_scales=np.r_[velocity[:3], velocity[6:], np.min(velocity[3:6])],
                motion_weights=values['motion_weights'])


def vehicle_tilt(quaternion):
    w, x, y, z = np.asarray(quaternion, float)
    return float(np.arccos(np.clip(1.-2.*(x*x+y*y), -1., 1.)))


def finite_array(value, shape, name):
    array = np.array(value, dtype=float, copy=True)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f'{name} must be a finite array of shape {shape}')
    array.setflags(write=False)
    return array


def pose_array(value, name):
    pose = finite_array(value, (7,), name)
    if not np.isclose(np.linalg.norm(pose[3:]), 1., atol=1e-8, rtol=0):
        raise ValueError(f'{name} requires a unit WXYZ quaternion')
    return pose


@dataclass(frozen=True)
class WholeBodyReference:
    vehicle_pose: Any
    body_velocity: Any
    body_acceleration: Any
    arm_position: Any
    arm_velocity: Any
    arm_acceleration: Any

    def __post_init__(self):
        count = np.asarray(self.arm_position).size
        object.__setattr__(self, 'vehicle_pose', pose_array(self.vehicle_pose, 'vehicle_pose'))
        for name in ('body_velocity', 'body_acceleration'):
            object.__setattr__(self, name, finite_array(getattr(self, name), (6,), name))
        for name in ('arm_position', 'arm_velocity', 'arm_acceleration'):
            object.__setattr__(self, name, finite_array(getattr(self, name), (count,), name))

    def as_payload(self):
        return {name: getattr(self, name).tolist() for name in self.__dataclass_fields__}


@dataclass(frozen=True)
class WholeBodyLimits:
    # Position bounds are world XYZ followed by arm positions.
    position_bounds: Any
    # Body linear/angular components followed by arm rates.
    velocity_limits: Any
    acceleration_limits: Any
    # Physical thruster forces and arm torques in actuator_names order.
    actuator_names: tuple[str, ...]
    effort_bounds: Any
    jerk_limits: Any = None
    max_vehicle_tilt: float = field(kw_only=True)
    vehicle_tilt_tracking_margin: float = field(default=0., kw_only=True)

    @property
    def reference_vehicle_tilt(self):
        return self.max_vehicle_tilt-self.vehicle_tilt_tracking_margin

    @property
    def admitted_start_vehicle_tilt(self):
        # A bounded measured tracking deviation may enter through a checked
        # return path. This is an operating-posture policy, not a hardware limit.
        return self.max_vehicle_tilt+self.vehicle_tilt_tracking_margin

    def validate(self, joint_count):
        if not np.isfinite(self.max_vehicle_tilt) or not 0 < self.max_vehicle_tilt < np.pi/2:
            raise ValueError('max_vehicle_tilt must be positive and less than pi/2 radians')
        if (not np.isfinite(self.vehicle_tilt_tracking_margin)
                or not 0 <= self.vehicle_tilt_tracking_margin < self.max_vehicle_tilt
                or self.admitted_start_vehicle_tilt >= np.pi/2):
            raise ValueError('vehicle_tilt_tracking_margin must be nonnegative and less than max_vehicle_tilt')
        values = {}
        for name, shape in (
            ('position_bounds', (3 + joint_count, 2)),
            ('velocity_limits', (6 + joint_count,)),
            ('acceleration_limits', (6 + joint_count,)),
            ('effort_bounds', (len(self.actuator_names), 2)),
        ):
            values[name] = finite_array(getattr(self, name), shape, name)
        if (not self.actuator_names or not all(isinstance(name, str) and name for name in self.actuator_names)
                or len(set(self.actuator_names)) != len(self.actuator_names)):
            raise ValueError('Actuator names must be nonempty and unique')
        for name in ('position_bounds', 'effort_bounds'):
            if np.any(values[name][:, 0] >= values[name][:, 1]):
                raise ValueError(f'{name} must contain ordered lower/upper bounds')
        for name in ('velocity_limits', 'acceleration_limits'):
            if np.any(values[name] <= 0):
                raise ValueError(f'{name} must be positive')
        if self.jerk_limits is not None:
            values['jerk_limits'] = finite_array(self.jerk_limits, (6 + joint_count,), 'jerk_limits')
            if np.any(values['jerk_limits'] <= 0):
                raise ValueError('jerk_limits must be positive')
        return WholeBodyLimits(
            **values, actuator_names=tuple(self.actuator_names), max_vehicle_tilt=float(self.max_vehicle_tilt),
            vehicle_tilt_tracking_margin=float(self.vehicle_tilt_tracking_margin))


@dataclass(frozen=True)
class ToolPositionConstraint:
    """World-frame tool-position ball that applies to the entire reference."""
    center: Any
    radius: float

    def __post_init__(self):
        object.__setattr__(self, 'center', finite_array(self.center, (3,), 'tool constraint center'))
        if (isinstance(self.radius, (bool, np.bool_))
                or not isinstance(self.radius, (int,float,np.integer,np.floating))
                or not np.isfinite(self.radius) or self.radius <= 0):
            raise ValueError('Tool position constraint radius must be finite and positive')
        object.__setattr__(self, 'radius', float(self.radius))

    def contains(self, point):
        point = finite_array(point, (3,), 'tool position')
        return bool(np.linalg.norm(point-self.center) <= self.radius+1e-12)

    def as_payload(self):
        return dict(center=self.center.tolist(), radius=self.radius)


def validate_collision_mode(mode):
    if not isinstance(mode, str) or mode not in ('swept', 'sampled'):
        raise ValueError('collision_validation must be swept or sampled')
    return mode


@dataclass(frozen=True)
class WholeBodyPlanningRequest:
    robot_prefix: str
    frame_id: str
    state_stamp_ns: int
    start: WholeBodyReference
    goal_tool_pose: Any
    joint_names: tuple[str, ...]
    limits: WholeBodyLimits
    model_profile_json: str
    scene_revision: str
    time_limit: float = 1.
    position_tolerance: float = .01
    orientation_tolerance: float = .05
    motion_weights: Any = DEFAULT_MOTION_WEIGHTS
    vehicle_heading: Any = None
    base_align_weight: float = 0.
    heading_mode: str = 'path_heading'
    tool_position_constraint: ToolPositionConstraint | None = None
    heading_preference_weight: float = DEFAULT_HEADING_PREFERENCE_WEIGHT
    collision_validation: str = 'swept'

    def __post_init__(self):
        from simlab.motion_planning.heading import validate_heading_mode
        validate_heading_mode(self.heading_mode)
        validate_collision_mode(self.collision_validation)
        if not all(isinstance(value, str) and value
                   for value in (self.robot_prefix, self.frame_id, self.scene_revision)):
            raise ValueError('Robot, world frame and scene revision are required')
        if (isinstance(self.state_stamp_ns, bool) or not isinstance(self.state_stamp_ns, int)
                or self.state_stamp_ns < 0):
            raise ValueError('State acquisition timestamp must be nonnegative integer nanoseconds')
        count = len(self.start.arm_position)
        if count == 0:
            raise ValueError('At least one arm joint is required for a whole-body planning request')
        names = tuple(self.joint_names)
        if (len(names) != count or len(set(names)) != count
                or not all(isinstance(name, str) and name for name in names)):
            raise ValueError('Joint names must match the start state and be unique')
        for name in ('time_limit', 'position_tolerance', 'orientation_tolerance'):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be finite and positive')
        model = json.loads(self.model_profile_json)
        if not isinstance(model, dict):
            raise ValueError('Model profile must be a JSON object')
        if not all(isinstance(model.get(part), dict) and model[part]
                   for part in ('vehicle', 'manipulator')):
            raise ValueError('Vehicle and manipulator model blocks are required')
        # Copy through JSON to reject nonfinite/nonserializable model snapshots.
        canonical = json.dumps(model, sort_keys=True, separators=(',', ':'), allow_nan=False)
        object.__setattr__(self, 'model_profile_json', canonical)
        object.__setattr__(self, 'joint_names', names)
        object.__setattr__(self, 'goal_tool_pose', pose_array(self.goal_tool_pose, 'goal_tool_pose'))
        constraint = self.tool_position_constraint
        if isinstance(constraint, dict):
            constraint = ToolPositionConstraint(**constraint)
        if constraint is not None:
            if not isinstance(constraint, ToolPositionConstraint):
                raise ValueError('Invalid tool position path constraint')
            if not constraint.contains(self.goal_tool_pose[:3]):
                raise ValueError('Tool goal is outside its declared path constraint')
        object.__setattr__(self, 'tool_position_constraint', constraint)
        if (isinstance(self.heading_preference_weight, (bool, np.bool_))
                or not np.isfinite(self.heading_preference_weight) or self.heading_preference_weight < 0):
            raise ValueError('Travel-heading preference must be finite and nonnegative')
        limits = self.limits.validate(count)
        object.__setattr__(self, 'limits', limits)
        if self.vehicle_heading is not None:
            from simlab.motion_planning.kinematics.inverse.base import horizontal_heading
            direction = finite_array(self.vehicle_heading, (3,), 'vehicle_heading')
            horizontal_heading(direction)
            object.__setattr__(self, 'vehicle_heading', direction)
        if not np.isfinite(self.base_align_weight) or self.base_align_weight < 0:
            raise ValueError('Arm/base alignment weight must be finite and nonnegative')
        weights = finite_array(self.motion_weights, (4,), 'motion_weights')
        if np.any(weights <= 0):
            raise ValueError('motion_weights must be positive')
        object.__setattr__(self, 'motion_weights', weights)
        position = np.r_[self.start.vehicle_pose[:3], self.start.arm_position]
        if np.any(position < limits.position_bounds[:, 0]) or np.any(position > limits.position_bounds[:, 1]):
            raise ValueError('Start configuration is outside declared bounds')
        if vehicle_tilt(self.start.vehicle_pose[3:]) > limits.admitted_start_vehicle_tilt+1e-9:
            raise ValueError('Start vehicle attitude exceeds the admitted tilt recovery region '
                f'(measured={np.degrees(vehicle_tilt(self.start.vehicle_pose[3:])):.5f} deg, '
                f'planning_limit={np.degrees(limits.max_vehicle_tilt):.5f} deg, '
                f'admission_limit={np.degrees(limits.admitted_start_vehicle_tilt):.5f} deg)')

    @property
    def model_profile(self):
        """Return an owned copy of the captured model, using the existing format."""
        return json.loads(self.model_profile_json)

    @property
    def model_revision(self):
        return hashlib.sha256(self.model_profile_json.encode()).hexdigest()

    def as_payload(self):
        return dict(
            schema='simlab.whole_body_request.v3',
            robot_prefix=self.robot_prefix, frame_id=self.frame_id,
            state_stamp_ns=self.state_stamp_ns, start=self.start.as_payload(),
            goal_tool_pose=self.goal_tool_pose.tolist(), joint_names=list(self.joint_names),
            limits={name: (getattr(self.limits, name).tolist()
                          if isinstance(getattr(self.limits, name), np.ndarray)
                          else getattr(self.limits, name))
                    for name in self.limits.__dataclass_fields__},
            model_profile=self.model_profile, model_revision=self.model_revision,
            scene_revision=self.scene_revision, time_limit=self.time_limit,
            position_tolerance=self.position_tolerance,
            orientation_tolerance=self.orientation_tolerance, motion_weights=self.motion_weights.tolist(),
            vehicle_heading=None if self.vehicle_heading is None else self.vehicle_heading.tolist(),
            base_align_weight=float(self.base_align_weight), heading_mode=self.heading_mode,
            tool_position_constraint=None if self.tool_position_constraint is None else self.tool_position_constraint.as_payload(),
            heading_preference_weight=float(self.heading_preference_weight),
            collision_validation=self.collision_validation)

    @classmethod
    def from_payload(cls, payload):
        data = copy.deepcopy(payload)
        if data.pop('schema', None) != 'simlab.whole_body_request.v3':
            raise ValueError('Unsupported whole-body request schema')
        revision = data.pop('model_revision')
        data['model_profile_json'] = json.dumps(data.pop('model_profile'), allow_nan=False)
        data['start'] = WholeBodyReference(**data['start'])
        data['limits'] = WholeBodyLimits(**data['limits'])
        request = cls(**data)
        if request.model_revision != revision:
            raise ValueError('Model revision does not match its snapshot')
        return request
