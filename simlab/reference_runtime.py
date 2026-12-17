"""Execution time, immutable issued samples, and optional observer boundaries.

This module does not sample trajectories, calculate controller commands, or
publish actuator outputs. Those operations remain in the execution owner.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
import math
from types import MappingProxyType
import time

import numpy as np
from builtin_interfaces.msg import Time


# Only observational values cross the snapshot boundary. Device handles, mocap
# message objects, controllers and other mutable runtime owners do not.
STATE_FIELDS = frozenset((
    'pose', 'body_vel', 'body_acc', 'ned_vel', 'q', 'dq', 'ddq',
    'grasper_q', 'grasper_qdot', 'status', 'sim_time', 'dt', 'control_time_ns',
    'feedback_age_sec', 'feedback_valid', 'body_forces', 'arm_effort',
    'vehicle_disturbance', 'arm_disturbance', 'vehicle_control_power_abs',
    'vehicle_control_energy_abs', 'arm_control_power_abs', 'arm_control_energy_abs',
    'arm_payload_mass', 'arm_gravity', 'tool_pose', 'tool_velocity', 'tool_geometry',
))
REFERENCE_FIELDS = frozenset((
    'pose', 'body_vel', 'body_acc', 'q', 'dq', 'ddq', 'trajectory_direction',
    'tool_pose', 'tool_velocity', 'world_pose',
))


def _freeze(value):
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise TypeError('Issued samples require numeric arrays')
        # Bytes own the storage: callers cannot re-enable array writes.
        return np.frombuffer(value.tobytes(), dtype=value.dtype).reshape(value.shape)
    if isinstance(value, np.generic):
        return _freeze(value.item())
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    if value is None or isinstance(value, (str, bytes, bool, int, float, Enum)):
        return value
    raise TypeError(f'Unsupported issued-sample value: {type(value).__name__}')


def _sample(values, fields):
    return MappingProxyType({name: _freeze(value) for name, value in values.items() if name in fields})


def _stamp(value, name, *, optional=False):
    if optional and value is None:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(f'{name} must be a nonnegative integer nanosecond stamp')
    return int(value)


def stamp_message(stamp_ns):
    """Build a ROS header stamp without a floating-point seconds round trip."""
    value = _stamp(stamp_ns, 'stamp_ns')
    return Time(sec=value // 1_000_000_000, nanosec=value % 1_000_000_000)


@dataclass(frozen=True)
class IssuedReference:
    """One coherent state/reference pair; all consumers share its identities.

    ``reference_stamp_ns`` describes the sampled reference, ``feedback_stamp_ns``
    the measurement, and ``command_stamp_ns`` the committed actuator publication.
    ROS stamps are separate from the execution clock used to sample a trajectory.
    """
    state: Mapping
    reference: Mapping
    reference_stamp_ns: int | None
    feedback_stamp_ns: int | None
    command_stamp_ns: int | None
    plan_id: str = ''
    plan_revision: int = 0
    execution_time_sec: float | None = None
    active: bool = False

    def __post_init__(self):
        for name, fields in (('state', STATE_FIELDS), ('reference', REFERENCE_FIELDS)):
            object.__setattr__(self, name, _sample(getattr(self, name), fields))
        for name in ('reference_stamp_ns', 'feedback_stamp_ns', 'command_stamp_ns'):
            object.__setattr__(self, name, _stamp(getattr(self, name), name, optional=True))
        if not isinstance(self.plan_id, str):
            raise ValueError('plan_id must be a string')
        object.__setattr__(self, 'plan_revision', _stamp(self.plan_revision, 'plan_revision'))
        if self.execution_time_sec is not None and not math.isfinite(self.execution_time_sec):
            raise ValueError('execution_time_sec must be finite')
        object.__setattr__(self, 'active', bool(self.active))

    @classmethod
    def capture(cls, *, state, reference, reference_stamp_ns=None, feedback_stamp_ns=None,
                command_stamp_ns=None, plan_id='', plan_revision=0,
                execution_time_sec=None, active=False):
        return cls(state, reference, reference_stamp_ns, feedback_stamp_ns,
                   command_stamp_ns, plan_id, plan_revision, execution_time_sec, active)

    def with_derived(self, *, state=None, reference=None):
        """Attach calculated observations without recopying the captured sample."""
        def enriched(original, additions, fields):
            if not additions:
                return original
            unknown = set(additions) - fields
            if unknown:
                raise ValueError(f'Unknown issued-sample fields: {sorted(unknown)}')
            return MappingProxyType(dict(original) | {key: _freeze(value) for key, value in additions.items()})
        return self._with_frozen_fields(state=enriched(self.state, state, STATE_FIELDS),
            reference=enriched(self.reference, reference, REFERENCE_FIELDS))

    def _with_frozen_fields(self, **changes):
        # Only the validated methods below use this constructor. Original frozen
        # fields retain ownership; attaching metadata does not recopy sample data.
        updated = object.__new__(type(self))
        for name in self.__dataclass_fields__:
            object.__setattr__(updated, name, changes.get(name, getattr(self, name)))
        return updated

    def committed(self, command_stamp_ns):
        """Record successful publication; retain the original sampled values."""
        return self._with_frozen_fields(command_stamp_ns=_stamp(command_stamp_ns, 'command_stamp_ns'))


class ExecutionClock:
    """One owner-selected clock for every trajectory in a control loop.

    Normal execution follows monotonic time, unaffected by system-clock jumps.
    Explicit ROS-time execution follows ROS time, including pauses. ROS header
    timestamps must still come from the node clock, not this monotonic value.
    """
    def __init__(self, *, use_ros_time=False, monotonic_now=None):
        self.use_ros_time = bool(use_ros_time)
        self._monotonic_now = time.monotonic if monotonic_now is None else monotonic_now
        self._previous = None

    def now(self, ros_now_ns=None):
        value = (_stamp(ros_now_ns, 'ros_now_ns') / 1_000_000_000
                 if self.use_ros_time else float(self._monotonic_now()))
        if not math.isfinite(value):
            raise ValueError('Execution clock must be finite')
        if self._previous is not None and value < self._previous:
            raise ValueError('Execution clock moved backwards')
        self._previous = value
        return value

    def reset(self):
        self._previous = None


@dataclass(frozen=True)
class ObserverStatus:
    healthy: bool
    failures: int = 0
    consecutive_failures: int = 0
    last_error: str | None = None


class ObserverRegistry:
    """Named optional consumers cannot turn a publication error into a stop.

    Only explicitly submitted observers are isolated. Critical calculation,
    reference validation, gate and actuator publication stay outside this class.
    ``on_failure`` is a required-state repair such as invalidating arrival metrics;
    an exception in that repair propagates rather than leave stale valid state.
    """
    def __init__(self):
        self._statuses = {}

    def status(self, name):
        return self._statuses.get(name)

    @property
    def statuses(self):
        return MappingProxyType(dict(self._statuses))

    @staticmethod
    def _log(logger, level, message):
        if logger is None:
            return
        try:
            getattr(logger, level)(message)
        except Exception:
            # A failed logger is another optional output. Observer health remains
            # available through status(); logging must not revoke valid control.
            pass

    def run(self, name, callback, *args, on_failure=None, logger=None, **kwargs):
        if not isinstance(name, str) or not name:
            raise ValueError('Observer names must be nonempty strings')
        previous = self._statuses.get(name)
        try:
            callback(*args, **kwargs)
        except Exception as error:
            message = f'{type(error).__name__}: {error}'
            self._statuses[name] = ObserverStatus(False,
                1 + (previous.failures if previous else 0),
                1 + (previous.consecutive_failures if previous else 0), message)
            if on_failure is not None:
                on_failure(error)
            if previous is None or previous.healthy:
                self._log(logger, 'warning', f'Optional observer {name} failed: {message}')
            return False
        if previous is not None and not previous.healthy:
            self._log(logger, 'info', f'Optional observer {name} recovered')
        self._statuses[name] = ObserverStatus(True,
            previous.failures if previous else 0, 0, previous.last_error if previous else None)
        return True
