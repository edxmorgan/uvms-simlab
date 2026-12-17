from abc import ABC, abstractmethod

import numpy as np
from rclpy.node import Node


def paired_control(vehicle_fn, arm_fn, *, vehicle, arm, dt, feedback=None):
    """Evaluate one coherent tick, using a joint command API when available."""
    owner = getattr(vehicle_fn, '__self__', None)
    if owner is not None and owner is getattr(arm_fn, '__self__', None):
        joint = getattr(owner, 'whole_body_controller', None)
        if callable(joint):
            return joint(**vehicle, **arm, dt=dt, feedback=feedback)
    return (vehicle_fn(**vehicle, dt=dt, feedback=feedback),
            arm_fn(**arm, dt=dt, feedback=feedback))


class ControllerTemplate(ABC):
    """Base interface for UVMS vehicle and arm controllers.

    ``feedback`` is the shared robot state snapshot for this control tick,
    including estimated disturbances and the control timestamp. Controllers
    consume the fields they need; transport and lifecycle belong to Robot.
    """

    name: str = ""
    registry_name: str = ""
    configuration_fields: tuple = ()
    tuning_fields = {}
    integral_fields = {}

    def __init__(self, node: Node, arm_dof: int = 4, robot_prefix: str = ""):
        self.node = node
        self.arm_dof = int(arm_dof)
        self.robot_prefix = str(robot_prefix)

    @staticmethod
    def vector(values, expected_size: int, label: str) -> np.ndarray:
        vector = np.asarray(values, dtype=float).reshape(-1)
        if vector.size != expected_size:
            raise ValueError(f"{label} must have {expected_size} elements, got {vector.size}")
        return vector

    def arm_vector(self, values, label: str) -> np.ndarray:
        return self.vector(values, self.arm_dof + 1, label)

    def initialize_tuning(self):
        """Load defaults and an optional saved profile once, after construction."""
        from simlab.controller_profiles import controller_defaults, read_profile
        values = controller_defaults(self.registry_name, self.robot_prefix,
            execution_options='vehicle_slew_rate' in self.tuning_fields)
        if set(values) != set(self.tuning_fields):
            raise ValueError(f'Incomplete tuning defaults for {self.registry_name}')
        parameter = f'{self.robot_prefix}{self.registry_name.lower()}_profile'
        if not self.node.has_parameter(parameter):
            self.node.declare_parameter(parameter, '')
        path = self.node.get_parameter(parameter).value
        if path:
            values.update(read_profile(path, self.registry_name))
        self.apply_gains(values)

    def tuning_schema(self):
        return {name: dict(spec, shape=list(np.asarray(getattr(self, name)).shape))
                for name, spec in self.tuning_fields.items()}

    def apply_gains(self, gains):
        """Validate the entire batch before changing parameters or integral state."""
        if not isinstance(gains, dict) or not gains or not set(gains).issubset(self.tuning_fields):
            raise ValueError('set_gains requires supported gain arrays only')
        validated = {}
        for name, values in gains.items():
            spec = self.tuning_fields[name]
            value = np.asarray(values)
            if value.dtype.kind not in 'iuf':
                raise ValueError(f'{name} requires numeric values')
            value = value.astype(float)
            shape = spec['shape'] if 'shape' in spec else np.asarray(getattr(self, name)).shape
            if value.shape != tuple(shape) or not np.isfinite(value).all():
                raise ValueError(f'invalid gain array {name}')
            if np.any(value < spec.get('minimum', -np.inf)):
                raise ValueError(f'{name} is below its minimum')
            if 'exclusive_minimum' in spec and np.any(value <= spec['exclusive_minimum']):
                raise ValueError(f'{name} must be positive')
            if np.any(value > spec.get('maximum', np.inf)):
                raise ValueError(f'{name} exceeds its maximum')
            validated[name] = value.copy()
        for name, buffer in self.integral_fields.items():
            if name in validated and hasattr(self, name):
                changed = validated[name] != getattr(self, name)
                setattr(self, buffer, np.where(changed, 0., getattr(self, buffer)))
        for name, value in validated.items():
            setattr(self, name, value)

    def reset_controller_state(self) -> None:
        """Clear controller memory before a new independent control segment."""
        return

    def set_model_profile(self, model) -> None:
        """Opt-in contract; never infer model layout for an unknown plugin."""
        raise NotImplementedError(f'{self.registry_name} does not support model profiles')

    def configuration_snapshot(self) -> dict:
        """Read effective arrays, not just the name of the requested profile."""
        def value(v):
            if hasattr(v, 'full'):
                v = v.full()
            if isinstance(v, np.ndarray):
                return v.tolist()
            if isinstance(v, tuple):
                return list(v)
            if isinstance(v, np.generic):
                return v.item()
            return v
        return dict(schema_version=1, controller=self.registry_name,
                    implementation=f'{type(self).__module__}.{type(self).__qualname__}',
                    tuning_schema=self.tuning_schema(),
                    model_profile_sha256=getattr(self, 'model_profile_sha256', ''),
                    active_model_revision=getattr(self,'active_model_revision',0),
                    parameters={name: value(getattr(self, name)) for name in self.configuration_fields})

    @abstractmethod
    def vehicle_controller(
        self,
        state: np.ndarray,
        target_pos: np.ndarray,
        target_vel: np.ndarray,
        target_acc: np.ndarray,
        dt: float,
        *, feedback=None,
    ) -> np.ndarray:
        raise NotImplementedError

    @abstractmethod
    def arm_controller(
        self,
        q: np.ndarray,
        q_dot: np.ndarray,
        q_ref: np.ndarray,
        dq_ref: np.ndarray,
        ddq_ref: np.ndarray,
        dt: float,
        *, feedback=None,
    ) -> np.ndarray:
        raise NotImplementedError
