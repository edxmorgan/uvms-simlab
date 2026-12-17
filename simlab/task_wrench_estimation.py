"""Read-only equivalent tool-wrench inference; never uses injection as an input."""
import time

import numpy as np
from ament_index_python.packages import get_package_share_directory
from control_msgs.msg import DynamicJointState
from rclpy.time import Time
from rclpy.qos import qos_profile_sensor_data
from simlab.msg import TaskWrenchEstimate
from simlab.disturbance_feedback import disturbance_state, disturbance_component
from simlab.motion_planning.kinematics.forward.tool_wrench import ToolWrenchMapper
from simlab.controller_profiles import ARM_DEFAULTS


def infer_wrench(mapper, joints, estimates, covariance):
    """Weighted SVD with rank detection; missing rows are never replaced by zero."""
    jacobian, transform = mapper.geometry(joints)
    rotation = np.zeros((6, 6))
    rotation[:3, :3] = rotation[3:, 3:] = transform[:3, :3]
    mapping = jacobian.T @ rotation
    # Whiten with the complete covariance: force/torque correlations matter
    # when translating wrench origins. Never discard them after publishing.
    values = np.asarray(estimates)
    matrix = np.asarray(covariance, dtype=float)
    if matrix.shape != (values.size, values.size):
        raise ValueError('generalized covariance has wrong shape')
    variance = np.diag(matrix)
    mask = np.isfinite(values) & np.isfinite(variance) & (variance > 0.)
    selected = matrix[np.ix_(mask, mask)]
    if not np.isfinite(selected).all() or not np.allclose(selected, selected.T, rtol=1e-8, atol=1e-12):
        raise ValueError('generalized covariance is nonfinite or asymmetric')
    factor = np.linalg.cholesky(selected)
    a = np.linalg.solve(factor, mapping[mask])
    b = np.linalg.solve(factor, values[mask])
    scale = np.linalg.norm(a, axis=0)
    scale[scale == 0.] = 1.
    u, s, vt = np.linalg.svd(a / scale, full_matrices=False)
    rank = int(np.count_nonzero(s > (s[0]*1e-8 if s.size else 0.)))
    result = dict(rank=rank, observations=int(mask.sum()), valid=rank == 6,
                  wrench=np.full(6, np.nan), covariance=np.full((6, 6), np.nan),
                  residual=np.full(10, np.nan))
    if rank != 6:
        return result
    inverse = ((vt.T / s) @ u.T) / scale[:, None]
    result['wrench'] = inverse @ b
    result['covariance'] = inverse @ inverse.T
    result['residual'][mask] = values[mask] - mapping[mask] @ result['wrench']
    return result


class TaskWrenchObserver:
    """Shares the standard disturbance node lifecycle, without control authority."""
    def __init__(self, node, prefix):
        self.node, self.prefix = node, prefix
        self.latest = None
        self.mapper = None
        self.publisher = node.create_publisher(
            TaskWrenchEstimate, '/'+prefix+'/disturbance/task_estimate', 10)
        self.subscription = node.create_subscription(DynamicJointState,
            '/dynamic_joint_states', self.receive, qos_profile_sensor_data)
        self.timer = node.create_timer(.05, self.publish)

    def receive(self, message):
        self.latest = (message, time.monotonic())

    def publish(self):
        output = TaskWrenchEstimate()
        output.header.frame_id = self.prefix+'joint_4'
        output.header.stamp = self.node.get_clock().now().to_msg()
        output.covariance = [float('nan')]*36
        output.generalized_residual = [float('nan')]*10
        output.force_residual_norm = output.torque_residual_norm = float('nan')
        wrench = np.full(6, np.nan)
        try:
            if self.latest is None:
                raise ValueError('joint-state telemetry unavailable')
            message, receipt = self.latest
            output.header.stamp = message.header.stamp
            age = (self.node.get_clock().now()-Time.from_msg(message.header.stamp)).nanoseconds/1e9
            if time.monotonic()-receipt >= .5 or not 0. <= age < .5:
                raise ValueError('joint-state telemetry stale')
            fields = {n: dict(zip(v.interface_names, v.values))
                      for n, v in zip(message.joint_names, message.interface_values)}
            joints = [fields.get(self.prefix+'_axis_'+axis, {}).get('filtered_position', np.nan)
                      for axis in 'edcb']
            estimates = []
            covariance = np.zeros((10, 10))
            used_parts = []
            for label, suffix, start, count in [('vehicle', 'IOs', 0, 6),
                                                ('arm', '_arm_IOs', 6, 4)]:
                snapshot = disturbance_state(fields.get(self.prefix+suffix, {}),
                                             message.header.stamp, arm=label == 'arm')
                selected = [disturbance_component(snapshot, i) for i in range(count)]
                estimates.extend(value for value, _, _ in selected)
                if snapshot['covariance'] is not None:
                    covariance[start:start+count, start:start+count] = snapshot['covariance']
                if any(np.isfinite(value) for value, _, _ in selected):
                    used_parts.append(label)
            if self.mapper is None:
                self.mapper = ToolWrenchMapper(get_package_share_directory('simlab'),
                                              ARM_DEFAULTS.base_T0_new, ARM_DEFAULTS.tipOffset)
            result = infer_wrench(self.mapper, joints, estimates, covariance)
            output.rank, output.observations = result['rank'], result['observations']
            output.valid = result['valid']
            covariance_status = '; '.join('full '+part+' wrench covariance' for part in used_parts)
            if len(used_parts) == 2:
                covariance_status += '; cross-system independence approximation'
            output.status = ('equivalent wrench; '+covariance_status if output.valid
                             else 'insufficient observable wrench directions')
            if output.valid and output.observations == 6:
                output.status += '; no redundant consistency check'
            wrench = result['wrench']
            output.covariance = result['covariance'].ravel().tolist()
            output.generalized_residual = result['residual'].tolist()
            for name, indices in [('force', slice(0, 3)), ('torque', slice(3, 10))]:
                residual = result['residual'][indices]
                finite = residual[np.isfinite(residual)]
                setattr(output, name+'_residual_norm',
                        float(np.linalg.norm(finite)) if finite.size else float('nan'))
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
            output.status = str(error)
        for i, vector in enumerate((output.wrench.force, output.wrench.torque)):
            for j, axis in enumerate('xyz'):
                setattr(vector, axis, float(wrench[3*i+j]))
        self.publisher.publish(output)
