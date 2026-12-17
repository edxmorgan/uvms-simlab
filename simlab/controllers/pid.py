import os

import ament_index_python
import casadi as ca
import numpy as np
from rclpy.node import Node

from simlab.controllers.base import ControllerTemplate
from simlab.controller_profiles import select_controller_defaults


class LowLevelPidController(ControllerTemplate):
    name = "PID"
    registry_name = "PID"
    tuning_fields = {name: {'component': 'arm' if name.startswith('arm_') else 'vehicle',
                            'minimum': 0.0, 'shape': [5 if name.startswith('arm_') else 6]}
                     for name in ('kp', 'ki', 'kd', 'arm_kp', 'arm_ki', 'arm_kd')}
    integral_fields = {'ki': 'vehicle_pid_i_buffer', 'arm_ki': 'arm_pid_i_buffer'}
    attitude_error = 'so3_log_body'
    configuration_fields = ('calibration_feedback_only', 'attitude_error', 'kp', 'ki', 'kd', 'vehicle_i_limit', 'arm_kp', 'arm_ki',
                            'arm_kd', 'arm_u_min', 'arm_u_max',
                            'vehicle_model_params', 'arm_model_params', 'uv_u_min', 'uv_u_max')

    def set_model_profile(self, model) -> None:
        self.vehicle_model_params = model.vehicle_baseline
        self.arm_model_params = model.arm_baseline
        self.model_profile_sha256 = model.sha256

    def __init__(self, node: Node, arm_dof: int = 4, robot_prefix: str = ""):
        super().__init__(node, arm_dof, robot_prefix)
        package_share_directory = ament_index_python.get_package_share_directory("simlab")

        uv_pid_controller_path = os.path.join(
            package_share_directory,
            "model_functions/vehicle/uv_reg_pid_controller.casadi",
        )
        self.uv_pid_controller = ca.Function.load(uv_pid_controller_path)
        self.arm_params, self.vehicle_params = select_controller_defaults(self.robot_prefix)
        self.vehicle_pid_i_buffer = np.zeros(6, dtype=float)
        self.vehicle_i_limit = self.vehicle_params.i_limit
        self.vehicle_model_params = self.vehicle_params.model_params
        self.uv_u_min = np.asarray(self.vehicle_params.u_min, dtype=float)
        self.uv_u_max = np.asarray(self.vehicle_params.u_max, dtype=float)

        arm_pid_controller_path = os.path.join(
            package_share_directory,
            "model_functions/arm/arm_pid.casadi",
        )
        self.arm_pid_controller = ca.Function.load(arm_pid_controller_path)
        self.arm_pid_i_buffer = np.zeros(self.arm_dof + 1, dtype=float)
        self.arm_u_max = self.arm_vector(
            list(self.arm_params.u_max) + list(self.arm_params.grasper_u_max),
            "arm_u_max",
        )
        self.arm_u_min = self.arm_vector(
            list(self.arm_params.u_min) + list(self.arm_params.grasper_u_min),
            "arm_u_min",
        )
        self.arm_model_params = self.arm_params.sim_p
        self.calibration_feedback_only = False
        self.initialize_tuning()
        self.node.get_logger().info(
            f"PID params for {self.robot_prefix or 'default'}: "
            f"arm_profile={self.arm_params.profile_name}, "
            f"vehicle_profile={self.vehicle_params.profile_name}, "
            f"arm_kp={self.arm_kp[:self.arm_dof].tolist()}, "
            f"arm_ki={self.arm_ki[:self.arm_dof].tolist()}, "
            f"arm_kd={self.arm_kd[:self.arm_dof].tolist()}"
        )

    def reset_controller_state(self) -> None:
        self.vehicle_pid_i_buffer = np.zeros(6, dtype=float)
        self.arm_pid_i_buffer = np.zeros(self.arm_dof + 1, dtype=float)

    def vehicle_controller(
        self,
        state: np.ndarray,
        target_pos: np.ndarray,
        target_vel: np.ndarray,
        target_acc: np.ndarray,
        dt: float,
        *, feedback=None,
    ) -> np.ndarray:
        state = self.vector(state, 12, "state")
        target_pos = self.vector(target_pos, 6, "target_pos")
        target_vel = self.vector(target_vel, 6, "target_vel")

        buf = self.vector(self.vehicle_pid_i_buffer, 6, 'vehicle integral state')
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError('controller dt must be finite and positive')
        command, integral = self.uv_pid_controller(
            (np.zeros_like(np.asarray(self.vehicle_model_params, dtype=float))
             if getattr(self, "calibration_feedback_only", False) else self.vehicle_model_params), self.kp, self.ki, self.kd,
            ca.DM(buf), ca.DM(state), ca.DM(target_pos), ca.DM(target_vel),
            float(dt),
            self.vehicle_i_limit, self.uv_u_min, self.uv_u_max)
        command = self.vector(command, 6, 'vehicle wrench')
        integral = self.vector(integral, 6, 'vehicle integral state')
        if not np.isfinite(np.r_[command, integral]).all():
            raise ValueError('controller returned invalid wrench or integral state')
        self.vehicle_pid_i_buffer = integral.copy()
        return command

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
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError('PID arm dt must be finite and positive')
        q = self.arm_vector(q, "q")
        q_dot = self.arm_vector(q_dot, "q_dot")
        q_ref = self.arm_vector(q_ref, "q_ref")

        buf = self.arm_vector(self.arm_pid_i_buffer, 'arm integral state')

        u_sat, err, buf_next = self.arm_pid_controller(
            ca.DM(q),
            ca.DM(q_dot),
            ca.DM(q_ref),
            ca.DM(self.arm_kp),
            ca.DM(self.arm_ki),
            ca.DM(self.arm_kd),
            ca.DM(buf),
            float(dt),
            ca.DM(self.arm_u_max),
            ca.DM(self.arm_u_min),
            ca.DM(np.zeros_like(np.asarray(self.arm_model_params, dtype=float))
                  if getattr(self, "calibration_feedback_only", False) else self.arm_model_params),
        )

        command = self.arm_vector(u_sat, 'arm effort')
        error = self.arm_vector(err, 'arm error')
        next_integral = self.arm_vector(buf_next, 'arm integral state')
        if not np.all(np.isfinite(np.r_[command, error, next_integral])):
            raise ValueError('PID returned nonfinite arm output')
        self.arm_pid_i_buffer = next_integral.copy()
        return command
