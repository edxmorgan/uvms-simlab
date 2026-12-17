"""Controller context and performance telemetry."""
import hashlib
import math
import time
import uuid
from collections.abc import Mapping
from enum import Enum
from std_msgs.msg import String
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
import json
import numpy as np


def json_value(value):
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Mapping):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    return value


def encode(value):
    return json.dumps(json_value(value), sort_keys=True, allow_nan=False)


class ControllerTrace:
    def __init__(self, node, prefix):
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         reliability=ReliabilityPolicy.RELIABLE)
        self.context_pub = node.create_publisher(String, f'/{prefix}/controller/context', qos)
        self.kinematics_pub = node.create_publisher(String, f'/{prefix}/performance/kinematics', 10)
        self.session = str(uuid.uuid4())
        self.revision = 0
        self._signature = None
        self._identity = None
        self._configs = {}
        self._checked = -float('inf')
        self._labels = None
        self._pending_context = False

    def context(self, robot, stamp, force=False):
        components = {part: getattr(getattr(robot, part+'_controller_fn', None), '__self__', None)
                      for part in ('vehicle', 'arm')}
        identity = tuple(id(c) for c in components.values())
        now = time.monotonic()
        check_configuration = force or identity != self._identity or now-self._checked >= 1.
        labels = (getattr(robot, 'controller_name', None), getattr(robot, 'control_mode', None),
                  getattr(robot, 'control_space', None))
        if not check_configuration and labels == self._labels and not self._pending_context:
            return dict(session_id=self.session, revision=self.revision)
        if check_configuration:
            self._configs = {}
            for part, controller in components.items():
                if controller is None:
                    self._configs[part] = {'available': False}
                    continue
                try:
                    self._configs[part] = controller.configuration_snapshot()
                except Exception as exc:
                    self._configs[part] = {'available': False, 'error': str(exc),
                        'controller': getattr(controller, 'registry_name', type(controller).__name__)}
            self._identity, self._checked = identity, now
        context = dict(schema_version=1, robot_prefix=robot.prefix,
            selected_controller=getattr(robot, 'controller_name', None),
            control_mode=getattr(robot, 'control_mode', None),
            control_space=getattr(robot, 'control_space', None),
            component_semantics='bound controller implementations; control_mode determines routing',
            components=self._configs)
        signature = encode(context)
        if signature != self._signature:
            next_revision = self.revision+1
            context.update(session_id=self.session, revision=next_revision,
                stamp_ns=stamp.sec*1000000000+stamp.nanosec,
                configuration_sha256=hashlib.sha256(signature.encode()).hexdigest())
            self._pending_context = True
            self.context_pub.publish(String(data=encode(context)))
            self.revision = next_revision
            self._signature = signature
        self._pending_context = False
        self._labels = labels
        return dict(session_id=self.session, revision=self.revision)

    def kinematics(self, robot, stamp, state, reference, metrics, *, issued=None,
                   publication_timing=None):
        context = self.context(robot, stamp)
        if self.kinematics_pub.get_subscription_count() == 0:
            return
        issued = issued if issued is not None else getattr(robot, '_issued_reference', None)
        if issued is not None:
            state, reference = issued.state, issued.reference
        fields = ('pose','body_vel','body_acc','q','dq','ddq','tool_pose','tool_velocity',
                  'trajectory_direction','sim_time','feedback_age_sec','feedback_valid','tool_geometry')
        payload = dict(schema_version=1, stamp_ns=stamp.sec*1000000000+stamp.nanosec,
            robot_prefix=robot.prefix, context=context,
            controller_interval_sec=getattr(robot, '_control_interval', None),
            frames={'vehicle_pose':'map NED: xyz metres, xyz Euler radians',
                    'body_velocity':'body FRD: m/s, rad/s',
                    'body_acceleration':'body-coordinate derivatives: m/s^2, rad/s^2',
                    'tool_pose':'map NWU: xyz metres, xyz Euler radians',
                    'tool_velocity':'tool-origin linear velocity in map NWU: m/s',
                    'joint_order':['axis_e','axis_d','axis_c','axis_b']},
            current={k:state[k] for k in fields if k in state},
            reference={k:reference[k] for k in fields if k in reference},
            published_command=getattr(robot, '_metric_recorded_command', None),
            metrics=metrics)
        # Publication measurements belong to this explicit call, never the
        # robot's cached prior/off-cycle command. A matching identity is required
        # even when a caller supplies a record explicitly.
        payload['command_publication_timing'] = (
            dict(publication_timing)
            if (issued is not None and issued.command_stamp_ns is not None
                and isinstance(publication_timing, Mapping)
                and publication_timing.get('command_stamp_ns') == issued.command_stamp_ns
                and publication_timing.get('reference_stamp_ns') == issued.reference_stamp_ns
                and publication_timing.get('feedback_stamp_ns') == issued.feedback_stamp_ns)
            else None)
        # Full callback timing is only known after this in-cycle observer has
        # returned. Keep the prior callback's own sequence and timestamps; never
        # relabel it as the current issued command. Off-cycle publications omit
        # it rather than claiming a one-cycle lag that they cannot establish.
        timing_in_progress = getattr(robot, '_control_cycle_timing_in_progress', False)
        completed = getattr(robot, '_completed_control_cycle_timing', None)
        payload['previous_completed_control_cycle'] = (
            dict(completed) if timing_in_progress and isinstance(completed, Mapping) else None)
        payload['timing_emitting_control_cycle_sequence'] = (
            getattr(robot, '_control_cycle_sequence', None) if timing_in_progress else None)
        payload.update(reference_stamp_ns=issued.reference_stamp_ns if issued is not None else None,
            feedback_stamp_ns=(issued.feedback_stamp_ns if issued is not None
                               else getattr(robot, '_state_stamp_ns', None)),
            command_stamp_ns=issued.command_stamp_ns if issued is not None else None,
            execution_time_sec=issued.execution_time_sec if issued is not None else None,
            execution_clock=('ros' if getattr(robot, '_control_uses_ros_time', False) else 'monotonic'),
            plan_id=issued.plan_id if issued is not None else None,
            plan_revision=issued.plan_revision if issued is not None else None)
        self.kinematics_pub.publish(String(data=encode(payload)))
