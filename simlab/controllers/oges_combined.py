"""SimLab transport for the unified QP with both original CLF conditions."""
import time
import numpy as np
from scipy.linalg import block_diag
from scipy.spatial.transform import Rotation

from simlab.controllers.oges_common import OgesControllerBase


def reference_acceleration_in_current_body(rotation, desired_rotation, angular_velocity,
                                           desired_twist, desired_acceleration):
    """Differentiate the desired twist after transporting it to current axes."""
    transport = rotation.T @ desired_rotation
    v = transport @ np.asarray(desired_twist[:3])
    omega = transport @ np.asarray(desired_twist[3:])
    return np.r_[transport @ desired_acceleration[:3]
                 + np.cross(omega-angular_velocity, v),
                 transport @ desired_acceleration[3:]
                 - np.cross(angular_velocity, omega)]


class OgesCombinedController(OgesControllerBase):
    registry_name = 'OursQPOASES'
    # Unify command calculation without replacing the original two conditions
    # by their sum. The summed formulation is a different control law.
    decrease = 'separate'
    configuration_fields = OgesControllerBase.configuration_fields + (
        'decrease', 'vehicle_slew_rate', 'arm_slew_rate', 'power_penalty',
        'reference_acceleration_feedforward', 'optimization',
        'damping_correction_scale', 'sum_decrease', 'weighted_selection', 'relaxation_weight')
    tuning_fields = dict(OgesControllerBase.tuning_fields,
        vehicle_slew_rate=dict(component='vehicle', shape=[6], minimum=0.),
        arm_slew_rate=dict(component='arm', shape=[4], minimum=0.),
        power_penalty=dict(component='vehicle', shape=[], minimum=0.),
        reference_acceleration_feedforward=dict(component='vehicle', shape=[], minimum=0., maximum=1.),
        damping_correction_scale=dict(component='vehicle', shape=[], minimum=0., maximum=1.),
        sum_decrease=dict(component='vehicle', shape=[], minimum=0., maximum=1.),
        weighted_selection=dict(component='vehicle', shape=[], minimum=0., maximum=1.),
        relaxation_weight=dict(component='vehicle', shape=[], exclusive_minimum=0.))

    def __init__(self, node, arm_dof=4, robot_prefix=''):
        self._policy_cache = {}
        super().__init__(node, arm_dof, robot_prefix)
        self.last_diagnostics = None
        self.last_evaluation = None
        self._previous_effort = None

    def apply_gains(self, gains):
        """Prepare structural ablations outside the control callback, atomically."""
        if not isinstance(gains, dict):
            raise ValueError('set_gains requires a mapping')
        flags = {}
        for name in ('sum_decrease', 'weighted_selection'):
            value = np.asarray(gains.get(name, getattr(self, name, 0.)))
            if value.shape != () or value.dtype.kind not in 'iuf' or value.item() not in (0., 1.):
                raise ValueError(f'{name} must be exactly 0 or 1')
            flags[name] = bool(value.item())
        weight = np.asarray(gains.get('relaxation_weight', getattr(self, 'relaxation_weight', 1.)))
        if (weight.shape != () or weight.dtype.kind not in 'iuf'
                or not np.isfinite(weight.item()) or weight.item() <= 0):
            raise ValueError('relaxation_weight must be a finite positive scalar')
        decrease = 'combined' if flags['sum_decrease'] else 'separate'
        optimization = 'weighted' if flags['weighted_selection'] else 'lexicographic'
        if flags['sum_decrease'] and flags['weighted_selection']:
            raise ValueError('weighted selection requires separate decrease conditions')
        key = (decrease, optimization, float(weight) if flags['weighted_selection'] else 1.)
        policy = self._policy_cache.get(key)
        if policy is None:
            from namor import uvms_policy
            policy = uvms_policy(self.arm_dof, decrease=decrease, optimization=optimization,
                relaxation_weight=key[2], disturbance_aware=self.disturbance_mode != 'none',
                include_grasper=True, solver_backend=self.solver_backend)
        super().apply_gains(gains)
        self._policy_cache[key] = policy
        self.uvms_policy = policy
        self.decrease, self.optimization = decrease, optimization

    def reset_controller_state(self):
        self.last_diagnostics = None
        self.last_evaluation = None
        self._previous_effort = None

    def whole_body_controller(self, state, target_pos, target_vel, target_acc,
                              q, q_dot, q_ref, dq_ref, ddq_ref, dt, *, feedback=None):
        self.last_diagnostics = None
        self.last_evaluation = None
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError('OGES combined dt must be finite and positive')
        x = self.vector(state, 12, 'vehicle state')
        target = self.vector(target_pos, 6, 'vehicle reference')
        q, q_dot, q_ref, dq_ref, ddq_ref = [self.arm_vector(v, label) for v, label in (
            (q, 'q'), (q_dot, 'q_dot'), (q_ref, 'q_ref'), (dq_ref, 'dq_ref'), (ddq_ref, 'ddq_ref'))]
        n = self.arm_dof
        Hv = np.asarray(self.M_uv_matrix(self.blue.sim_p), dtype=float)
        Dv = np.asarray(self.Dp_uv_vec(x[6:], self.blue.sim_p), dtype=float)
        Fv = np.asarray(self.g_uv_vec(x[:6], self.blue.sim_p)
                        + self.C_uv_mat(x[6:], self.blue.sim_p)@x[6:]).ravel()+Dv@x[6:]
        Ha = np.asarray(self.M_arm_matrix(q[:n], self.alpha_params.step_model_params), dtype=float)
        Fa = np.asarray(self.Cqot_arm_vector(q[:n], q_dot[:n], self.alpha_params.step_model_params)
                        + self.g_arm_vec(q[:n], self.alpha_params.step_model_params)
                        + self.B_arm_vec(q_dot[:n], self.alpha_params.step_model_params)).ravel()
        mass = block_diag(Hv, Ha)
        weights = np.hstack((np.asarray(self.vehicle_weights).reshape(4, 6),
                             np.asarray(self.arm_weights).reshape(4, n))).ravel()
        args = dict(
            state=np.r_[x[:3], Rotation.from_euler('xyz', x[3:6]).as_quat()[[3, 0, 1, 2]],
                        x[6:], q, q_dot],
            reference=np.r_[target[:3], Rotation.from_euler('xyz', target[3:]).as_quat()[[3, 0, 1, 2]], q_ref],
            reference_velocity=np.r_[self.vector(target_vel, 6, 'body velocity reference'), dq_ref],
            reference_acceleration=np.r_[self.vector(target_acc, 6, 'body acceleration reference'), ddq_ref],
            weights=weights, decay_scales=[self.vehicle_w_scale, self.arm_w_scale],
            mass=mass, effort_metric=np.linalg.solve(mass, np.eye(6+n)),
            modeled_effort=np.r_[Fv, Fa], preferred_offset=np.zeros(6+n),
            vehicle_damping=float(self.damping_correction_scale)*Dv,
            lower=np.r_[self.blue.u_min, self.arm_u_min],
            upper=np.r_[self.blue.u_max, self.arm_u_max],
            grasper_kp=self.grasper_kp, grasper_kd=self.grasper_kd)
        if self.disturbance_mode != 'none':
            snapshot = feedback or {}
            parts = [self._disturbance_arguments(part, snapshot.get(part+'_disturbance'),
                     snapshot.get('control_time_ns')) for part in ('vehicle', 'arm')]
            # Keep the existing admission rule: an unobservable arm estimate
            # contributes no compensation; vehicle compensation is unaffected.
            parts[1] = parts[1] or [np.zeros(n), np.zeros((n, n))]
            args['disturbance_mean'] = np.r_[parts[0][0], parts[1][0]]
            args['uncertainty_factor'] = block_diag(parts[0][1], parts[1][1])
        slew = np.r_[self.vehicle_slew_rate, self.arm_slew_rate]
        if np.any(slew > 0):
            anchor = self._previous_effort
            if anchor is None:
                snapshot = feedback or {}
                anchor = np.r_[snapshot.get('body_forces', np.zeros(6)),
                               snapshot.get('arm_effort', np.zeros(n+1))[:n]]
            anchor = np.clip(np.asarray(anchor), args['lower'][:6+n], args['upper'][:6+n])
            step = np.where(slew > 0, slew*dt, np.inf)
            # Both stages receive the same reachable effort box. There is no
            # output filter that could invalidate the solved CLF constraints.
            args['lower'] = np.r_[np.maximum(args['lower'][:6+n], anchor-step), args['lower'][6+n:]]
            args['upper'] = np.r_[np.minimum(args['upper'][:6+n], anchor+step), args['upper'][6+n:]]
        feedforward = float(self.reference_acceleration_feedforward)
        penalty = float(self.power_penalty)
        if feedforward > 0 or penalty > 0:
            rotation = Rotation.from_euler('xyz', x[3:6]).as_matrix()
            desired_rotation = Rotation.from_euler('xyz', target[3:]).as_matrix()
            desired_twist = block_diag(rotation.T@desired_rotation,
                                      rotation.T@desired_rotation)@np.asarray(target_vel)
        if feedforward > 0:
            acceleration = reference_acceleration_in_current_body(
                rotation, desired_rotation, x[9:12], np.asarray(target_vel),
                np.asarray(target_acc))
            # Only the Stage 2 center changes. Bounds, CLF rows and the minimum
            # relaxation priority remain exactly the same at this state.
            args['preferred_offset'] = feedforward * mass @ np.r_[acceleration, ddq_ref[:n]]
        if penalty > 0:
            # Stage 2 adds a convex squared mechanical-power surrogate.
            # Completing the square retains the existing two-stage allocator;
            # Stage 1 and all decrease constraints remain unchanged.
            metric = args['effort_metric']
            velocity = np.r_[x[6:], q_dot[:n]]
            new_metric = metric + penalty*np.diag(velocity**2)
            preferred = args['modeled_effort'] - args.get('disturbance_mean', 0.)
            preferred = preferred - np.r_[args['vehicle_damping']@(x[6:]-desired_twist), np.zeros(n)]
            preferred = preferred + args['preferred_offset']
            center = np.linalg.solve(new_metric, metric@preferred)
            args['effort_metric'] = new_metric
            args['preferred_offset'] = args['preferred_offset'] + center-preferred
        self.last_diagnostics = None
        started = time.perf_counter()
        self.last_evaluation = dict(inputs=args, valid=False, status='evaluation started')
        if np.any(slew > 0):
            self.last_evaluation['configuration_inputs'] = dict(args,
                lower=np.r_[self.blue.u_min,self.arm_u_min],
                upper=np.r_[self.blue.u_max,self.arm_u_max])
        try:
            result = self.uvms_policy(**args)
        except Exception as exc:
            self.last_evaluation.update(status=str(exc),
                duration_sec=time.perf_counter()-started)
            raise ValueError(f'OGES combined: solver evaluation failed: {exc}') from exc
        command = np.asarray(result['command'], dtype=float).ravel()
        self.last_evaluation['duration_sec'] = time.perf_counter()-started
        if command.shape != (7+n,) or not np.isfinite(command).all():
            self.last_evaluation['status'] = 'invalid bounded CLF output'
            raise ValueError('OGES combined: invalid bounded CLF output')
        self._previous_effort = command[:6+n].copy()
        self.last_diagnostics = {key: np.asarray(value, dtype=float).copy()
                                 for key, value in result.items() if key != 'command'}
        self.last_evaluation.update(valid=True, status='success',
            diagnostics=self.last_diagnostics, command=command)
        return command[:6], command[6:]


class OgesCombinedMeanController(OgesCombinedController):
    registry_name = 'OursMeanQPOASES'
    disturbance_mode = 'mean'


class OgesCombinedIpoptController(OgesCombinedController):
    registry_name = 'OursIPOPT'
    solver_backend = 'ipopt'


class OgesCombinedMeanIpoptController(OgesCombinedIpoptController):
    registry_name = 'OursMeanIPOPT'
    disturbance_mode = 'mean'


class OgesCombinedAwareController(OgesCombinedController):
    """Preserve both age-predicted uncertainty margins in one QP."""
    registry_name = 'OursAwareQPOASES'
    disturbance_mode = 'aware'
    configuration_fields = OgesCombinedController.configuration_fields + (
        'vehicle_disturbance_risk', 'arm_disturbance_risk')
    tuning_fields = dict(OgesCombinedController.tuning_fields, **{
        part+'_disturbance_risk': dict(component=part, shape=[],
            exclusive_minimum=0., maximum=np.nextafter(.5, 0.))
        for part in ('arm', 'vehicle')})


class OgesCombinedAwareIpoptController(OgesCombinedAwareController):
    registry_name = 'OursAwareIPOPT'
    solver_backend = 'ipopt'
