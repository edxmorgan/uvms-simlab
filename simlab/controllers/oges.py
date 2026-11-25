import numpy as np
from rclpy.node import Node

from simlab.controllers.base import ControllerTemplate
from simlab.dynamics_profiles import NominalModel, load_robot_dynamics_profile
from scipy.spatial.transform import Rotation
from simlab.controller_profiles import select_controller_defaults

try:
    from namor import OGES, geometric_vehicle_policy
    from namor import (
        load_alpha_reach_params,
        load_blue_rov_params,
        load_manipulator_model_function,
        load_uv_model_function,
    )
    NAMOR_IMPORT_ERROR = None
except ImportError as exc:
    OGES = None
    geometric_vehicle_policy = None
    load_alpha_reach_params = None
    load_blue_rov_params = None
    load_manipulator_model_function = None
    load_uv_model_function = None
    NAMOR_IMPORT_ERROR = exc

class OgesModelbasedController(ControllerTemplate):
    name = "OGES"
    registry_name = "Ours"
    attitude_error = 'so3_log_body'
    configuration_fields = ('attitude_error', 'vehicle_weights', 'arm_weights',
                            'vehicle_w_scale', 'arm_w_scale', 'arm_u_min', 'arm_u_max',
                            'grasper_kp', 'grasper_kd')

    tuning_fields = {
        name: dict(component=component, minimum=0.0,
                   shape=([24 if component == 'vehicle' else 16, 1] if name.endswith('weights') else []),
                   **({'exclusive_minimum': 0.0} if name.endswith(('weights', 'w_scale')) else {}))
        for component, names in (
            ('vehicle', ('vehicle_weights', 'vehicle_w_scale')),
            ('arm', ('arm_weights', 'arm_w_scale', 'grasper_kp', 'grasper_kd')))
        for name in names
    }

    for _part, _axes in (
            ('vehicle', ['Surge', 'Sway', 'Heave', 'Roll', 'Pitch', 'Yaw']),
            ('arm', ['axis_e', 'axis_d', 'axis_c', 'axis_b'])):
        tuning_fields[_part + '_weights']['editor'] = {
            'axes': _axes, 'groups': ['a1', 'a2', 'a12 (cross)', 'ac']}
    del _part, _axes

    def set_model_profile(self, model) -> None:
        # Loaders may return parameter classes. Instantiate before assigning to
        # avoid modifying defaults shared by other robots/controllers.
        import copy
        blue = self.blue() if isinstance(self.blue, type) else copy.copy(self.blue)
        alpha = self.alpha_params() if isinstance(self.alpha_params, type) else copy.copy(self.alpha_params)
        blue.sim_p = model.vehicle_oges
        alpha.step_model_params = model.arm_oges
        self.blue, self.alpha_params = blue, alpha
        self.model_profile_sha256 = model.sha256
        self.reset_controller_state()

    def configuration_snapshot(self) -> dict:
        result = super().configuration_snapshot()
        result['parameters'].update(
            vehicle_model=np.asarray(self.blue.sim_p, dtype=float).reshape(-1).tolist(),
            arm_model=np.asarray(self.alpha_params.step_model_params, dtype=float).reshape(-1).tolist(),
            vehicle_u_min=np.asarray(self.blue.u_min, dtype=float).tolist(),
            vehicle_u_max=np.asarray(self.blue.u_max, dtype=float).tolist())
        return result

    def __init__(self, node: Node, arm_dof: int = 4, robot_prefix: str = ""):
        super().__init__(node, arm_dof, robot_prefix)
        if NAMOR_IMPORT_ERROR is not None:
            raise ImportError(
                "OgesModelbasedController requires the optional 'namor' dependency."
            ) from NAMOR_IMPORT_ERROR
        self.uv_oges = OGES(n_dof=6, use_jit=False, cyclic_dims=(3, 4, 5))
        self.vehicle_policy = geometric_vehicle_policy(filter_control=False)

        self.arm_oges = OGES(n_dof=self.arm_dof, use_jit=True)
        self.arm_policy = self.arm_oges.manipulator_policy()

        self.blue = load_blue_rov_params()
        self.alpha_params = load_alpha_reach_params()
        self.arm_params, self.vehicle_params = select_controller_defaults(self.robot_prefix)
        # Model layout differs from the adapters, but the physical defaults do
        # not: include the same mounting pose, current and actuator limits.
        import copy
        self.blue = self.blue() if isinstance(self.blue, type) else copy.copy(self.blue)
        self.alpha_params = (self.alpha_params() if isinstance(self.alpha_params, type)
                             else copy.copy(self.alpha_params))
        self.blue.sim_p = np.r_[np.asarray(self.vehicle_params.model_params).ravel(),
                               np.asarray(self.vehicle_params.v_c).ravel()]
        self.blue.u_min = np.asarray(self.vehicle_params.u_min).copy()
        self.blue.u_max = np.asarray(self.vehicle_params.u_max).copy()
        self.alpha_params.step_model_params = np.r_[
            np.asarray(self.arm_params.sim_p).ravel(), self.arm_params.tipOffset]

        self.M_uv_matrix = load_uv_model_function("M_id.casadi")
        self.C_uv_mat = load_uv_model_function("C_id.casadi")
        self.g_uv_vec = load_uv_model_function("g_depth_id.casadi")
        self.Dp_uv_vec = load_uv_model_function("body_damping_matrix_id.casadi")

        self.M_arm_matrix = load_manipulator_model_function("alpha_id_D.casadi")
        self.Cqot_arm_vector = load_manipulator_model_function("alpha_id_Cqot.casadi")
        self.g_arm_vec = load_manipulator_model_function("alpha_id_g.casadi")
        self.B_arm_vec = load_manipulator_model_function("alpha_id_B.casadi")

        self.arm_u_min = self.arm_vector(
            list(self.arm_params.u_min) + list(self.arm_params.grasper_u_min),
            "arm_u_min",
        )
        self.arm_u_max = self.arm_vector(
            list(self.arm_params.u_max) + list(self.arm_params.grasper_u_max),
            "arm_u_max",
        )
        if 'real' not in robot_prefix:
            # Shared engineer-selected nominal model, independent of plant changes.
            model = NominalModel.from_profile(load_robot_dynamics_profile('dory_alpha', node))
            self.blue.sim_p = model.vehicle_oges
            self.alpha_params.step_model_params = model.arm_oges
            self.model_profile_sha256 = model.sha256

        self.initialize_tuning()

    def _evaluate_policy(self, subsystem, args, dt):
        """Call the controller API; DR overrides only this final evaluation."""
        policy = getattr(self, subsystem + '_policy')
        try:
            command = np.asarray(policy(*args)[0], dtype=float).reshape(-1)
        except RuntimeError as error:
            raise ValueError(f'OGES {subsystem}: bounded CLF solver evaluation failed: {error}') from error
        if not np.isfinite(command).all():
            raise ValueError(
                f'OGES {subsystem}: invalid bounded CLF output '
                '(invalid inputs, actuator bounds, or numerical solver failure)')
        return command

    def vehicle_controller(
        self,
        state: np.ndarray,
        target_pos: np.ndarray,
        target_vel: np.ndarray,
        target_acc: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        dt = float(dt)
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError('OGES vehicle dt must be finite and positive')

        vr_i = state[6:12].reshape(-1, 1)

        H_i = self.M_uv_matrix(self.blue.sim_p)
        C_i = self.C_uv_mat(vr_i, self.blue.sim_p)
        g_i = self.g_uv_vec(state[:6], self.blue.sim_p)
        Dp_i = self.Dp_uv_vec(vr_i, self.blue.sim_p)

        F_i = g_i + C_i @ vr_i + Dp_i @ vr_i
        N_i = np.linalg.inv(np.asarray(H_i, dtype=float))
        current_quaternion = Rotation.from_euler('xyz', state[3:6]).as_quat()[[3, 0, 1, 2]]
        target_quaternion = Rotation.from_euler('xyz', target_pos[3:6]).as_quat()[[3, 0, 1, 2]]
        native_state = np.r_[state[:3], current_quaternion, state[6:12]]
        native_target = np.r_[target_pos[:3], target_quaternion]

        target_body_vel_ref = target_vel.copy()
        target_body_acc_ref = target_acc.copy()
        preferred_offset = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)

        vehicle_policy_args = [
            native_state,
            self.vehicle_weights,
            N_i,
            H_i,
            F_i,
            native_target,
            target_body_vel_ref,
            target_body_acc_ref,
            self.vehicle_w_scale,
            self.blue.u_min,
            self.blue.u_max,
            preferred_offset,
            Dp_i,
        ]

        return self._evaluate_policy('vehicle', vehicle_policy_args, dt)

    def arm_controller(
        self,
        q: np.ndarray,
        q_dot: np.ndarray,
        q_ref: np.ndarray,
        dq_ref: np.ndarray,
        ddq_ref: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        dt = float(dt)
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError('OGES arm dt must be finite and positive')

        q_arm = q[: self.arm_dof]
        qdot_arm = q_dot[: self.arm_dof]
        H_i = self.M_arm_matrix(q_arm, self.alpha_params.step_model_params)
        Cqot_i = self.Cqot_arm_vector(q_arm, qdot_arm, self.alpha_params.step_model_params)
        g_i = self.g_arm_vec(q_arm, self.alpha_params.step_model_params)
        B_i = self.B_arm_vec(qdot_arm, self.alpha_params.step_model_params)

        F_i = Cqot_i + g_i + B_i
        N_i = np.linalg.inv(np.asarray(H_i, dtype=float))
        Jk = np.eye(self.arm_dof, dtype=float)
        Jk_ref = np.eye(self.arm_dof, dtype=float)
        preferred_offset = np.zeros(self.arm_dof, dtype=float)
        arm_policy_args = [
            np.concatenate((q, q_dot)), self.arm_weights, N_i, H_i, F_i,
            q_ref, dq_ref, ddq_ref, Jk, Jk_ref, self.arm_w_scale,
            self.arm_u_min, self.arm_u_max, preferred_offset,
            self.grasper_kp, self.grasper_kd,
        ]
        return self._evaluate_policy('arm', arm_policy_args, dt)
