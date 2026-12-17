"""Typed per-solve telemetry and infrequent, latched configuration snapshots.

The command owner supplies the evaluation directly, including replay routing.
No solver, model evaluation, or disk operation occurs in this publisher.
"""
import uuid
import casadi
import numpy as np
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from std_msgs.msg import String

from simlab.msg import LyapunovDiagnostics
from simlab.controller_trace import encode


def flat(value):
    return np.asarray(value, dtype=float).ravel(order='C').tolist()


class LyapunovRecorder:
    def __init__(self, node, prefix):
        self.prefix = prefix
        self.stream_id = uuid.uuid4().hex
        self.publisher = node.create_publisher(
            LyapunovDiagnostics, f'/{prefix}/controller/lyapunov', 256)
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         reliability=ReliabilityPolicy.RELIABLE)
        self.configuration_publisher = node.create_publisher(
            String, f'/{prefix}/controller/lyapunov_configuration', qos)
        self.sequence = 0
        self.revision = 0
        self.signature = None

    def publish(self, owner, evaluation, *, control_stamp_ns, feedback_stamp_ns,
                command_stamp_ns, interval_sec, published_command=()):
        self.sequence += 1
        if self.publisher.get_subscription_count() == 0:
            return
        args = evaluation['inputs']
        config_args = evaluation.get('configuration_inputs', args)
        decrease = getattr(owner, 'decrease', 'separate')
        optimization = getattr(owner, 'optimization', 'lexicographic')
        schema = 1 if (decrease, optimization) == ('separate', 'lexicographic') else 2
        # The signature compares exact small arrays. Full configuration JSON is
        # encoded only when gains, model parameters or limits actually change.
        arrays = [config_args[name] for name in ('weights', 'decay_scales', 'lower', 'upper',
                                              'grasper_kp', 'grasper_kd')]
        arrays += [owner.blue.sim_p, owner.alpha_params.step_model_params]
        arrays += [getattr(owner,key,0.) for key in
                   ('vehicle_slew_rate','arm_slew_rate','power_penalty',
                    'reference_acceleration_feedforward', 'damping_correction_scale',
                    'sum_decrease', 'weighted_selection', 'relaxation_weight')]
        signature = (id(owner), decrease, optimization,
            getattr(owner, 'vehicle_disturbance_risk', None),
            getattr(owner, 'arm_disturbance_risk', None),
            *(np.asarray(a, dtype=float).tobytes() for a in arrays))
        if signature != self.signature:
            revision = self.revision+1
            config = dict(schema_version=schema, robot_prefix=self.prefix, stream_id=self.stream_id,
                casadi_version=casadi.__version__,
                configuration_revision=revision, control_stamp_ns=control_stamp_ns,
                configuration=owner.configuration_snapshot(),
                solve_parameters={name: config_args[name] for name in
                    ('weights', 'decay_scales', 'lower', 'upper', 'grasper_kp', 'grasper_kd')},
                joint_order=['axis_e', 'axis_d', 'axis_c', 'axis_b'],
                state_layout='xyz, quaternion_wxyz, body_twist_FRD, q_with_grasper, dq_with_grasper',
                reference_layout='xyz, quaternion_wxyz, q_with_grasper',
                frames='pose map NED; twist and acceleration body FRD; joints actuator coordinates',
                derivative_semantics='predicted derivative uses nominal model and compensated disturbance mean',
                matrix_layout='row-major; vehicle row then arm row',
                effort_semantics='bounds and commands include grasper; CLF excludes grasper')
            config.update(component_count=2, condition_count=1 if decrease == 'combined' else 2,
                decrease=decrease, optimization=optimization,
                component_fields=['lyapunov', 'predicted_derivative', 'requested_decrease',
                                  'derivative_drift', 'acceleration_rows'],
                condition_fields=['minimum_relaxation', 'uncertainty_margin', 'decrease_residual'],
                minimum_relaxation_semantics='True minimum-relaxation solution for this condition formulation; not the weighted selected slack.',
                selected_slack_semantics='maximum(decrease_residual, 0) for weighted selection; minimum_relaxation for lexicographic selection')
            if 'configuration_inputs' in evaluation:
                config['per_evaluation_bounds'] = 'Diagnostic lower_effort/upper_effort are the reachable slew box; configuration solve_parameters are physical bounds.'
            self.configuration_publisher.publish(String(data=encode(config)))
            self.signature, self.revision = signature, revision
        msg = LyapunovDiagnostics()
        msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(
            int(command_stamp_ns or control_stamp_ns), 1_000_000_000)
        msg.schema_version = schema
        msg.stream_id = self.stream_id
        msg.robot_prefix = self.prefix
        msg.controller = owner.registry_name
        msg.solver_backend = owner.solver_backend
        msg.sequence = self.sequence
        msg.configuration_revision = self.revision
        msg.control_stamp_ns = int(control_stamp_ns)
        msg.feedback_stamp_ns = int(feedback_stamp_ns or 0)
        msg.command_stamp_ns = int(command_stamp_ns or 0)
        msg.control_interval_sec = float(interval_sec)
        msg.evaluation_duration_sec = float(evaluation.get('duration_sec', 0.))
        msg.valid = bool(evaluation['valid'])
        msg.status = evaluation['status']
        msg.arm_dof = owner.arm_dof
        for field in ('state', 'reference', 'reference_velocity', 'reference_acceleration'):
            setattr(msg, field, flat(args[field]))
        msg.lower_effort, msg.upper_effort = flat(args['lower']), flat(args['upper'])
        msg.disturbance_mean = flat(args.get('disturbance_mean', np.zeros(6+owner.arm_dof)))
        msg.published_command = flat(published_command)
        if msg.valid:
            diagnostics = evaluation['diagnostics']
            for field, key in (
                ('lyapunov', 'lyapunov_components'),
                ('minimum_relaxation', 'minimum_violation'),
                ('predicted_derivative', 'predicted_derivative'),
                ('requested_decrease', 'requested_decrease'),
                ('derivative_drift', 'derivative_drift'),
                ('acceleration_rows', 'acceleration_rows'),
                ('uncertainty_margin', 'uncertainty_margin'),
                ('decrease_residual', 'decrease_residual')):
                setattr(msg, field, flat(diagnostics[key]))
            msg.solver_command = flat(evaluation['command'])
        self.publisher.publish(msg)
