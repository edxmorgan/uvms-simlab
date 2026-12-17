import numpy as np
from rclpy.node import Node

from simlab.controllers.base import ControllerTemplate
from simlab.dynamics_profiles import NominalModel, load_robot_dynamics_profile
from simlab.controller_profiles import select_controller_defaults

try:
    from namor import OGES, validate_weight_components, predict_disturbance
    from namor import (
        load_alpha_reach_params,
        load_blue_rov_params,
        load_manipulator_model_function,
        load_uv_model_function,
    )
    NAMOR_IMPORT_ERROR = None
except ImportError as exc:
    NAMOR_IMPORT_ERROR = exc

class OgesControllerBase(ControllerTemplate):
    """Shared models, tuning, disturbance transport, and arm-only holding."""
    name = "OGES"
    disturbance_mode = "none"
    solver_backend = 'qpoases'
    attitude_error = 'so3_log_body'
    configuration_fields = ('disturbance_mode', 'solver_backend', 'attitude_error', 'vehicle_weights', 'arm_weights',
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

    def apply_gains(self, gains):
        # Validate the coupled weight condition through the source API before
        # the shared atomic update. Positive entries alone do not establish V>0.
        if isinstance(gains, dict):
            for part, n in (('vehicle', 6), ('arm', self.arm_dof)):
                name = part + '_weights'
                if name not in gains:
                    continue
                weights = np.asarray(gains[name])
                if weights.shape == (4*n, 1) and weights.dtype.kind in 'iuf':
                    a1, a2, a12 = np.split(weights[:3*n, 0], 3)
                    if not validate_weight_components(a1, a2, a12):
                        raise ValueError(f'{name} does not satisfy Namor\'s positive-definiteness requirement')
        super().apply_gains(gains)

    def set_effort_limits(self, limits):
        """Atomically reduce or restore physical bounds within installed limits."""
        names = ('vehicle_lower', 'vehicle_upper', 'arm_lower', 'arm_upper')
        if not isinstance(limits, dict) or set(limits) != set(names):
            raise ValueError('set_limits requires vehicle_lower/upper and arm_lower/upper')
        values = {name: self.vector(limits[name], 6 if name.startswith('vehicle') else self.arm_dof, name)
                  for name in names}
        for part, nominal in (('vehicle', self.vehicle_params), ('arm', self.arm_params)):
            lower, upper = values[part+'_lower'], values[part+'_upper']
            hard_lower, hard_upper = np.asarray(nominal.u_min), np.asarray(nominal.u_max)
            if (not np.isfinite(lower).all() or not np.isfinite(upper).all()
                    or np.any(lower >= upper) or np.any(lower > 0) or np.any(upper < 0)
                    or np.any(lower < hard_lower) or np.any(upper > hard_upper)):
                raise ValueError(f'{part} bounds must contain zero and fit installed effort limits')
        self.blue.u_min = values['vehicle_lower'].copy()
        self.blue.u_max = values['vehicle_upper'].copy()
        self.arm_u_min = np.r_[values['arm_lower'], self.arm_u_min[-1]]
        self.arm_u_max = np.r_[values['arm_upper'], self.arm_u_max[-1]]
        self.reset_controller_state()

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
                "Unified OGES requires the optional 'namor' dependency."
            ) from NAMOR_IMPORT_ERROR
        self.last_diagnostics_by_component = {}

        self.arm_oges = OGES(n_dof=self.arm_dof, use_jit=True, solver_backend=self.solver_backend)
        self.arm_policy = self.arm_oges.manipulator_policy(disturbance_aware=self.disturbance_mode != "none")
        # A constrained joint can temporarily make the load unidentifiable.
        # Keep the source's nominal law ready; never compile during execution.
        if self.disturbance_mode != 'none':
            self.arm_nominal_policy = self.arm_oges.manipulator_policy()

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

    def _disturbance_arguments(self, subsystem, snapshot, control_time_ns):
        if self.disturbance_mode == 'none':
            return []
        n = self.arm_dof if subsystem == 'arm' else 6
        frame = 'arm_joint_edcb' if subsystem == 'arm' else 'vehicle_body_frd'
        if not snapshot or not snapshot['valid']:
            raise ValueError(f'{self.registry_name} {subsystem}: disturbance estimate invalid/unavailable')
        if snapshot.get('frame') != frame:
            raise ValueError(f'{self.registry_name} {subsystem}: incomplete disturbance snapshot; relaunch updated hardware interfaces')
        observable = snapshot.get('observable')
        if subsystem == 'arm':
            if observable is None or len(observable) != n:
                raise ValueError(f'{self.registry_name} arm: disturbance observability unavailable')
            if not all(observable):
                return []
        mean = np.asarray(snapshot['mean'], dtype=float)
        if mean.shape != (n,) or not np.isfinite(mean).all():
            raise ValueError(f'{self.registry_name} {subsystem}: invalid disturbance mean')
        if self.disturbance_mode == 'mean':
            return [mean, np.zeros((n,n))]
        stamp = snapshot.get('posterior_stamp_ns')
        if stamp is None or control_time_ns is None:
            raise ValueError(f'{self.registry_name} {subsystem}: posterior epoch unavailable')
        age = (int(control_time_ns)-stamp)*1e-9
        if snapshot.get('process_covariance_rate') is None:
            raise ValueError(f'{self.registry_name} {subsystem}: EKF process covariance unavailable')
        # Integer timestamps are differenced before converting to seconds.
        # Namor owns prediction and uncertainty support; no duplicated EKF/noise.
        prediction = predict_disturbance(mean, snapshot['covariance'],
            estimate_time=0., control_time=age,
            process_covariance_rate=snapshot['process_covariance_rate'],
            risk=float(getattr(self, subsystem+'_disturbance_risk')))
        return [prediction.mean, prediction.uncertainty_factor]

    def _evaluate_policy(self, subsystem, args, *, policy=None):
        """Call the source controller API and validate its command."""
        if policy is None:
            policy = getattr(self, subsystem + '_policy')
        try:
            result = policy(*args)
            command = np.asarray(result[0], dtype=float).reshape(-1)
        except RuntimeError as error:
            raise ValueError(f'OGES {subsystem}: bounded CLF solver evaluation failed: {error}') from error
        if not np.isfinite(command).all():
            raise ValueError(
                f'OGES {subsystem}: invalid bounded CLF output '
                '(invalid inputs, actuator bounds, or numerical solver failure)')
        if len(result) >= 5:
            self.last_diagnostics_by_component[subsystem] = {
                key: np.asarray(result[index], dtype=float).copy()
                for index, key in enumerate(('lyapunov', 'decrease_residual',
                                            'bound_violation', 'correction_norm'), start=1)}
        return command

    def vehicle_controller(self, *args, **kwargs):
        raise ValueError('Unified OGES requires paired vehicle and arm references')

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
        disturbance_args = self._disturbance_arguments(
            'arm', (feedback or {}).get('arm_disturbance'),
            (feedback or {}).get('control_time_ns'))
        policy = (self.arm_nominal_policy if self.disturbance_mode != 'none' and not disturbance_args
                  else self.arm_policy)
        return self._evaluate_policy('arm', arm_policy_args + disturbance_args, policy=policy)

