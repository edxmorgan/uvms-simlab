"""Test-only independent solves used to certify unified-controller equivalence.

These classes are never registered, installed, or exposed as runtime controllers.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from namor import geometric_vehicle_policy
from simlab.controllers.oges_common import OgesControllerBase
from simlab.controllers.oges_combined import OgesCombinedAwareController


class IndependentController(OgesControllerBase):
    registry_name = 'OursQPOASES'

    def initialize_tuning(self):
        # The independent reference shares the common gains with production.
        # The composed solver's extra execution options have no independent equivalent.
        from simlab.controller_profiles import controller_defaults
        values = controller_defaults(self.registry_name, self.robot_prefix)
        self.apply_gains({key: values[key] for key in self.tuning_fields})

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.vehicle_policy = geometric_vehicle_policy(filter_control=False,
            disturbance_aware=self.disturbance_mode != 'none', solver_backend=self.solver_backend)

    def vehicle_controller(
        self,
        state: np.ndarray,
        target_pos: np.ndarray,
        target_vel: np.ndarray,
        target_acc: np.ndarray,
        dt: float,
        *, feedback=None,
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

        return self._evaluate_policy('vehicle', vehicle_policy_args +
            self._disturbance_arguments('vehicle', (feedback or {}).get('vehicle_disturbance'),
                (feedback or {}).get('control_time_ns')))


class IndependentMeanController(IndependentController):
    registry_name = 'OursMeanQPOASES'
    disturbance_mode = 'mean'


class IndependentAwareController(IndependentController):
    registry_name = 'OursAwareQPOASES'
    disturbance_mode = 'aware'
    configuration_fields = OgesControllerBase.configuration_fields + (
        'vehicle_disturbance_risk', 'arm_disturbance_risk')
    tuning_fields = dict(OgesControllerBase.tuning_fields, **{
        key: OgesCombinedAwareController.tuning_fields[key]
        for key in ('vehicle_disturbance_risk', 'arm_disturbance_risk')})
