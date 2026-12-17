"""ROS-independent IK contracts; an endpoint never certifies a safe trajectory.

Frame convention: arm requests use arm-base XYZ; whole-body requests use world
NWU XYZ/rotation matrices and vehicle XYZ/extrinsic XYZ Euler angles (radians).
Joint coordinates and mounting/tip transforms retain the exported model order.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
import time
from numpy.typing import ArrayLike

import numpy as np
from scipy.spatial.transform import Rotation


class IKCapability(Enum):
    MANIPULATOR_POSITION = 'position'
    WHOLE_BODY_POSE = 'pose'


class IKStatus(Enum):
    SUCCESS = 'success'
    INVALID_INPUT = 'invalid_input'
    FAILED = 'failed'


@dataclass(frozen=True)
class ManipulatorIKRequest:
    target_position: ArrayLike
    q: ArrayLike
    lower: ArrayLike
    upper: ArrayLike
    tip: ArrayLike
    position_tolerance: float = .001


@dataclass(frozen=True)
class WholeBodyIKRequest:
    q: ArrayLike
    world_pose: ArrayLike
    target_position: ArrayLike
    target_rotation: ArrayLike
    base: ArrayLike
    tip: ArrayLike
    lower: ArrayLike
    upper: ArrayLike
    position_tolerance: float = .01
    orientation_tolerance: float = .05
    base_align_weight: float = 0.
    vehicle_bounds: ArrayLike | None = None
    vehicle_heading: ArrayLike | None = None
    max_vehicle_tilt: float | None = None
    motion_scales: ArrayLike | None = None
    motion_weights: ArrayLike | None = None


@dataclass(frozen=True)
class IKResult:
    status: IKStatus
    joints: tuple[float, ...] | None = None
    vehicle_pose: tuple[float, ...] | None = None
    message: str = ''
    # Success means a solution was returned. Guarantees state what was checked.
    guarantees: frozenset[str] = frozenset()
    diagnostics: dict = field(default_factory=dict)

    @property
    def success(self):
        return self.status is IKStatus.SUCCESS


def finite_vector(value, size, name):
    vector = np.asarray(value, dtype=float)
    if vector.shape != (size,) or not np.all(np.isfinite(vector)):
        raise ValueError(f'{name} must be a finite vector of length {size}')
    return vector.copy()


def horizontal_heading(value):
    """World XYZ direction to a unit XY heading; vertical has no azimuth."""
    if value is None:
        return None
    direction = finite_vector(value, 3, 'vehicle heading')
    magnitude = np.linalg.norm(direction)
    if magnitude == 0:
        raise ValueError('Vehicle heading direction must be nonzero')
    horizontal = direction[:2] / magnitude
    norm = np.linalg.norm(horizontal)
    return None if norm <= 1e-8 else horizontal / norm


def vehicle_position_bounds(value):
    bounds = np.asarray(value, dtype=float)
    if bounds.shape != (3, 2) or not np.isfinite(bounds).all() or np.any(bounds[:, 0] >= bounds[:, 1]):
        raise ValueError("Vehicle bounds must be finite ordered XYZ intervals")
    return bounds


def validate_pose_request(request):
    horizontal_heading(request.vehicle_heading)
    if request.vehicle_bounds is not None:
        vehicle_position_bounds(request.vehicle_bounds)
    for name, size in (('q', 4), ('world_pose', 6), ('target_position', 3),
                       ('base', 6), ('tip', 6), ('lower', 4), ('upper', 4)):
        finite_vector(getattr(request, name), size, name)
    rotation = np.asarray(request.target_rotation, dtype=float)
    if (rotation.shape != (3, 3) or not np.all(np.isfinite(rotation)) or
            not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-8, rtol=0) or
            not np.isclose(np.linalg.det(rotation), 1., atol=1e-8, rtol=0)):
        raise ValueError('Target rotation must belong to SO(3)')
    lower, upper, q = map(np.asarray, (request.lower, request.upper, request.q))
    if np.any(lower >= upper):
        raise ValueError('Invalid joint bounds')
    for tolerance in (request.position_tolerance, request.orientation_tolerance):
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError('IK tolerances must be finite and positive')
    if not np.isfinite(request.base_align_weight) or request.base_align_weight < 0:
        raise ValueError('Alignment weight must be finite and nonnegative')


def validate_pose_endpoint(request, vehicle_pose, joints, fk):
    """Independent model check, shared by adapters and command acceptance."""
    pose = finite_vector(vehicle_pose, 6, 'vehicle solution')
    if request.vehicle_bounds is not None:
        bounds = vehicle_position_bounds(request.vehicle_bounds)
        if np.any(pose[:3] < bounds[:, 0]-1e-9) or np.any(pose[:3] > bounds[:, 1]+1e-9):
            raise ValueError('Vehicle solution outside bounds')
    q = finite_vector(joints, 4, 'joint solution')
    if np.any(q < np.asarray(request.lower)-1e-9) or np.any(q > np.asarray(request.upper)+1e-9):
        raise ValueError('Joint solution outside limits')
    actual = finite_vector(np.asarray(fk(q, request.base, pose, request.tip)[-1]).reshape(-1), 7, 'FK pose')
    pe = float(np.linalg.norm(actual[:3] - request.target_position))
    oe = float((Rotation.from_matrix(request.target_rotation).inv() *
                Rotation.from_quat(actual[[4, 5, 6, 3]])).magnitude())
    if pe > request.position_tolerance or oe > request.orientation_tolerance:
        raise ValueError(f'Endpoint error {pe:.4f} m, {np.degrees(oe):.2f} deg')
    heading = horizontal_heading(request.vehicle_heading)
    if heading is not None:
        forward = Rotation.from_euler('xyz', pose[3:]).as_matrix()[:2, 0]
        if np.linalg.norm(forward) <= 1e-8 or np.dot(forward, heading) <= 0:
            raise ValueError('Vehicle does not face the requested heading')
        error = np.arctan2(heading[0]*forward[1]-heading[1]*forward[0], np.dot(heading, forward))
        if abs(error) > 1e-5:
            raise ValueError('Vehicle heading does not meet the requested azimuth')
    return dict(position_error_m=pe, orientation_error_rad=oe, tool_pose_world_xyz_quat_wxyz=actual.tolist())


class IKTemplate(ABC):
    registry_name = ''
    capability: IKCapability

    @abstractmethod
    def solve_request(self, request) -> IKResult:
        """Return a per-call result; failure must contain no command coordinates."""


class ManipulatorIKTemplate(IKTemplate):
    capability = IKCapability.MANIPULATOR_POSITION


class WholeBodyIKTemplate(IKTemplate):
    capability = IKCapability.WHOLE_BODY_POSE

    def solve_request(self, request):
        if not isinstance(request, WholeBodyIKRequest):
            return IKResult(IKStatus.INVALID_INPUT, message='Expected world-frame pose request')
        try:
            validate_pose_request(request)
        except (ValueError, TypeError) as error:
            return IKResult(IKStatus.INVALID_INPUT, message=str(error))
        self.last_report = {}
        start = time.monotonic()
        try:
            pose, joints = self.solve(
                request.q, request.world_pose, request.target_position, request.target_rotation,
                request.base, request.tip, request.lower, request.upper,
                request.position_tolerance, request.orientation_tolerance,
                base_align_weight=request.base_align_weight,
                vehicle_heading=request.vehicle_heading,
                max_vehicle_tilt=request.max_vehicle_tilt,
                motion_scales=request.motion_scales, motion_weights=request.motion_weights,
                **({"vehicle_bounds": request.vehicle_bounds} if request.vehicle_bounds is not None else {}))
            errors = dict(self.last_report)
            errors.update(validate_pose_endpoint(request, pose, joints, self.fk))
            errors['elapsed_seconds'] = time.monotonic()-start
            return IKResult(IKStatus.SUCCESS, joints=tuple(joints), vehicle_pose=tuple(pose),
                            guarantees=frozenset({'finite_solution', 'joint_limits', 'endpoint_pose'}),
                            diagnostics=errors)
        except (ValueError, RuntimeError) as error:
            return IKResult(IKStatus.FAILED, message=str(error),
                            diagnostics=dict(self.last_report, elapsed_seconds=time.monotonic()-start))

    @abstractmethod
    def solve(self, q, world_pose, target_position, target_rotation, base, tip,
              lower, upper, position_tolerance=.01, orientation_tolerance=.05,
              base_align_weight=0., vehicle_heading=None, max_vehicle_tilt=None,
              motion_scales=None, motion_weights=None):
        """Numerical evaluator; provide fk for independent endpoint validation."""
