from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import json


class MotionPlanKind:
    """Execution shape produced by a motion-planning algorithm."""

    PATH = "path"
    TIMED_TRAJECTORY = "timed_trajectory"
    CONTROL_SEQUENCE = "control_sequence"


@dataclass
class MotionPlanResult:
    """Common result contract for split and integrated motion planners.

    Split planners such as OMPL usually fill ``xyz`` and ``quat_wxyz`` and let a
    trajectory generator time-parameterize the path. Integrated planners such as
    CHOMP/GPMP/MPC can fill ``time_from_start``, derivatives, or controls while
    still passing through the same high-level planning boundary.
    """

    is_success: bool
    kind: str = MotionPlanKind.PATH
    xyz: np.ndarray | None = None
    quat_wxyz: np.ndarray | None = None
    time_from_start: np.ndarray | None = None
    velocity: np.ndarray | None = None
    acceleration: np.ndarray | None = None
    control_sequence: np.ndarray | None = None
    path_length_cost: float = float("nan")
    geom_length: float = float("nan")
    message: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    # Optional whole-body extension. Vehicle fields above retain their callers.
    frame_id: str = ""
    joint_names: tuple[str, ...] = ()
    arm_position: np.ndarray | None = None
    arm_velocity: np.ndarray | None = None
    arm_acceleration: np.ndarray | None = None
    # Source-backend representation of the continuous curve. Dense knots alone
    # cannot specify interpolation or certify between-knot constraint adherence.
    trajectory_representation: dict[str, Any] = field(default_factory=dict)

    @property
    def is_whole_body(self) -> bool:
        return bool(self.joint_names) or any(value is not None for value in (
            self.arm_position, self.arm_velocity, self.arm_acceleration))

    @property
    def count(self) -> int:
        xyz = self.normalized_xyz()
        quat = self.normalized_quat_wxyz()
        if xyz.shape[0] == 0:
            return 0
        if quat.shape[0] == 0:
            return int(xyz.shape[0])
        return int(min(xyz.shape[0], quat.shape[0]))

    @property
    def can_transport_over_plan_vehicle_action(self) -> bool:
        # The current ROS action transports geometric paths only. Integrated
        # results are valid Python results, but timed trajectories and direct
        # control sequences need a richer execution transport before they can be
        # sent to Robot through PlanVehicle without losing information.
        return self.kind == MotionPlanKind.PATH and not self.is_whole_body

    @property
    def needs_trajectory_generator(self) -> bool:
        return self.kind == MotionPlanKind.PATH

    def normalized_xyz(self) -> np.ndarray:
        return _array_or_empty(self.xyz, width=3)

    def normalized_quat_wxyz(self) -> np.ndarray:
        xyz_count = self.normalized_xyz().shape[0]
        quat = _array_or_empty(self.quat_wxyz, width=4)
        if quat.shape[0] == 0 and xyz_count > 0:
            quat = np.zeros((xyz_count, 4), dtype=float)
            quat[:, 0] = 1.0
        return quat

    def as_action_payload(self) -> dict[str, Any]:
        if self.is_whole_body:
            raise ValueError("PlanVehicle cannot transport whole-body references")
        xyz = self.normalized_xyz()
        quat = self.normalized_quat_wxyz()
        count = min(int(xyz.shape[0]), int(quat.shape[0]))
        return {
            "is_success": bool(self.is_success),
            "success": bool(self.is_success),
            "kind": str(self.kind),
            "xyz": xyz[:count],
            "quat_wxyz": quat[:count],
            "count": int(count),
            "path_length_cost": float(self.path_length_cost),
            "geom_length": float(self.geom_length),
            "message": str(self.message),
            "metadata": dict(self.metadata),
        }


    def as_whole_body_payload(self) -> dict[str, Any]:
        """Lossless timed-reference transport; this checks structure, not physics.

        xyz/quaternion are world NWU, quaternion WXYZ. velocity/acceleration
        are body FRD twist and its body-coordinate derivative, each N x 6.
        The source backend must decode trajectory_representation to the exact
        continuous evaluator used during collision and dynamic validation.
        """
        if not self.is_success or self.kind != MotionPlanKind.TIMED_TRAJECTORY:
            raise ValueError('Whole-body transport requires a successful timed trajectory')
        names = tuple(self.joint_names)
        if (not isinstance(self.frame_id, str) or not self.frame_id or not names
                or not all(isinstance(name, str) and name for name in names)
                or len(set(names)) != len(names)):
            raise ValueError('World frame and unique joint names are required')
        times = np.asarray(self.time_from_start, dtype=float)
        if (times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all()
                or times[0] != 0 or np.any(np.diff(times) <= 0)):
            raise ValueError('Trajectory times must start at zero and strictly increase')
        count = len(times)
        fields = {
            'xyz': (self.xyz, 3), 'quat_wxyz': (self.quat_wxyz, 4),
            'velocity': (self.velocity, 6), 'acceleration': (self.acceleration, 6),
            'arm_position': (self.arm_position, len(names)),
            'arm_velocity': (self.arm_velocity, len(names)),
            'arm_acceleration': (self.arm_acceleration, len(names)),
        }
        payload = {}
        for name, (value, width) in fields.items():
            array = np.asarray(value, dtype=float)
            if array.shape != (count, width) or not np.isfinite(array).all():
                raise ValueError(f'{name} requires finite shape {(count, width)}')
            payload[name] = array.tolist()
        norms = np.linalg.norm(np.asarray(payload['quat_wxyz']), axis=1)
        if not np.allclose(norms, 1., atol=1e-8, rtol=0):
            raise ValueError('Trajectory orientation requires unit WXYZ quaternions')
        if (not isinstance(self.trajectory_representation, dict)
                or not isinstance(self.trajectory_representation.get('type'), str)
                or not self.trajectory_representation['type']):
            raise ValueError('A continuous trajectory representation type is required')
        if self.control_sequence is not None:
            raise ValueError('Whole-body reference transport does not support direct actuator controls')
        for name in ('path_length_cost', 'geom_length'):
            cost = float(getattr(self, name))
            if np.isinf(cost):
                raise ValueError(f'{name} must be finite or unavailable')
            payload[name] = None if np.isnan(cost) else cost
        payload.update(
            schema='simlab.whole_body_trajectory.v1', kind=self.kind,
            frame_id=self.frame_id, joint_names=list(names),
            time_from_start=times.tolist(), velocity_frame='body_FRD',
            acceleration_convention='body_velocity_derivative',
            trajectory_representation=self.trajectory_representation,
            metadata=self.metadata, message=self.message)
        # Enforce a portable finite wire representation and detach caller objects.
        return json.loads(json.dumps(payload, allow_nan=False))

    @classmethod
    def from_whole_body_payload(cls, payload):
        if payload.get('schema') != 'simlab.whole_body_trajectory.v1':
            raise ValueError('Unsupported whole-body trajectory schema')
        if (payload.get('velocity_frame') != 'body_FRD'
                or payload.get('acceleration_convention') != 'body_velocity_derivative'):
            raise ValueError('Unsupported whole-body derivative convention')
        result = cls(
            is_success=True, kind=payload['kind'], frame_id=payload['frame_id'],
            joint_names=tuple(payload['joint_names']),
            trajectory_representation=payload['trajectory_representation'],
            metadata=payload['metadata'], message=payload['message'],
            path_length_cost=(float('nan') if payload['path_length_cost'] is None else payload['path_length_cost']),
            geom_length=(float('nan') if payload['geom_length'] is None else payload['geom_length']),
            **{name: np.array(payload[name], dtype=float, copy=True) for name in (
                'xyz', 'quat_wxyz', 'velocity', 'acceleration', 'time_from_start',
                'arm_position', 'arm_velocity', 'arm_acceleration')})
        checked = result.as_whole_body_payload()
        result.metadata = checked['metadata']
        result.trajectory_representation = checked['trajectory_representation']
        return result





def _array_or_empty(value: Any, *, width: int) -> np.ndarray:
    if value is None:
        return np.empty((0, width), dtype=float)
    arr = np.asarray(value, dtype=float)
    if arr.size == 0:
        return np.empty((0, width), dtype=float)
    if arr.ndim == 1:
        if arr.size % width != 0:
            raise ValueError(f"array size {arr.size} is not divisible by {width}")
        arr = arr.reshape(-1, width)
    if arr.ndim != 2 or arr.shape[1] != width:
        raise ValueError(f"array must have shape (N, {width})")
    return arr
