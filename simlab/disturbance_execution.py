"""Opt-in admission of an externally armed, execution-synchronized disturbance.

The CLI remains the action owner. This monitor never starts a second action and
never changes an execution clock to accommodate a late disturbance. Recording,
reset and receiver generations must be ready while physics is still paused.
"""
from __future__ import annotations
from dataclasses import dataclass
import json
import math
import time


class DisturbanceAdmissionError(RuntimeError):
    pass


@dataclass(frozen=True)
class StartContext:
    execution_id: str
    origin_s: float
    vehicle_generation: int
    arm_generation: int

    def record(self):
        return dict(execution_id=self.execution_id, origin_s=self.origin_s,
                    generations=dict(vehicle=self.vehicle_generation, arm=self.arm_generation))


def validate_configuration(expected, actual):
    """Check the protocol frozen in the profile against the accepted action."""
    if not expected:
        return
    required = {'space','wrench_frame','dof','amplitude','waveform','correlation_time','frequency','cycles','seed'}
    if not required <= set(expected):
        raise ValueError('Synchronized disturbance profile must specify its complete forcing configuration')
    def same(a,b):
        if isinstance(a,(float,int)) and not isinstance(a,bool):
            return isinstance(b,(float,int)) and not isinstance(b,bool) and math.isclose(float(a),float(b),rel_tol=1e-12,abs_tol=1e-12)
        return a == b
    for key,source in [('space','space'),('wrench_frame','wrench_frame'),('correlation_time','correlation_time_s'),
                       ('frequency','frequency_hz'),('cycles','cycles'),('seed','seed')]:
        if not same(expected[key],actual.get(source)):
            raise ValueError(f'Synchronized disturbance configuration mismatch: {key}')
    channels = actual.get('channels',[])
    if [c.get('dof') for c in channels] != expected['dof']:
        raise ValueError('Synchronized disturbance configuration mismatch: dof')
    for key,field,default in [('amplitude','amplitude',None),('waveform','waveform',None),
                              ('phase','phase_deg',0.),('delay','delay_s',0.)]:
        values = expected.get(key,default)
        values = values if isinstance(values,list) else [values]
        if len(values)==1:
            values=values*len(channels)
        if len(values)!=len(channels) or not all(same(a,c.get(field)) for a,c in zip(values,channels)):
            raise ValueError(f'Synchronized disturbance configuration mismatch: {key}')
    if expected.get('end_frequency') is not None and not same(expected['end_frequency'],actual.get('end_frequency_hz')):
        raise ValueError('Synchronized disturbance configuration mismatch: end_frequency')


class DisturbanceExecutionStart:
    """Pure startup state machine; inputs carry monotonic receipt timestamps."""
    def __init__(self, timeout_s=15., freshness_s=.5, expected=None):
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError('Disturbance arm timeout must be finite and positive')
        self.timeout_s, self.freshness_s = float(timeout_s), float(freshness_s)
        self.expected = dict(expected or {})
        self.waiting_since = None
        self.context = None
        self.started_at = None
        self.armed = False
        self.releasing = False
        self.session_id = None
        self.initial_sequence = None
        self.failed = None

    def _fail(self, message):
        self.failed = str(message)
        raise DisturbanceAdmissionError(self.failed)

    def begin(self, execution_id, origin_s, receivers, now, expected_generations=None):
        if self.failed:
            self._fail(self.failed)
        if self.waiting_since is None:
            self.waiting_since = now
        if now-self.waiting_since > self.timeout_s:
            self._fail('Timed out waiting for fresh paused disturbance receivers')
        if self.context is not None:
            if execution_id != self.context.execution_id:
                self._fail('Execution changed before disturbance release was confirmed')
            return self.context
        if not execution_id or not math.isfinite(origin_s) or origin_s < 0:
            self._fail('Missing execution identity or invalid execution origin')
        if set(receivers) != {'vehicle', 'arm'}:
            return None
        if expected_generations is not None:
            if set(expected_generations) != {'vehicle','arm'}:
                self._fail('Missing observed reset generations')
            if any(int(receivers[c][0]['generation']) != expected_generations[c] for c in expected_generations):
                return None  # A heartbeat from before the acknowledged reset is not admission evidence.
        for component, (state, received) in receivers.items():
            if now-received > self.freshness_s or now < received:
                return None
            if not state['paused']:
                self._fail('Synchronized disturbance requires both components paused after reset')
            if state['lease_active'] or state['lease_owner']:
                self._fail('Previous disturbance lease must release before another execution')
        self.context = StartContext(str(execution_id), float(origin_s),
            int(receivers['vehicle'][0]['generation']), int(receivers['arm'][0]['generation']))
        # Vehicle dynamics_time and the reference use the same reset plant clock.
        if not math.isclose(float(receivers['vehicle'][0]['dynamics_time']),origin_s,abs_tol=1e-9,rel_tol=0):
            self._fail('Paused reference and disturbance clock origins differ')
        self.started_at = now
        return self.context

    def ready(self, status, receivers, now):
        if self.failed:
            self._fail(self.failed)
        if self.context is None:
            return False
        if not self.armed and now-self.started_at > self.timeout_s:
            self._fail('Timed out waiting for synchronized disturbance admission')
        if status is None or set(receivers) != {'vehicle','arm'}:
            return False
        message, received = status
        if now-received > self.freshness_s or now < received:
            if self.releasing:
                self._fail('Synchronized disturbance status became stale during release')
            return False
        config = message.get('configuration', {})
        if config.get('execution_id') != self.context.execution_id:
            return False
        if config.get('execution_synchronized') is not True:
            self._fail('Matching disturbance action was not execution-synchronized')
        session = message.get('session_id')
        if not session:
            self._fail('Disturbance action has no session identity')
        if self.session_id is not None and session != self.session_id:
            self._fail('Disturbance action session changed during admission')
        self.session_id = session
        try:
            validate_configuration(self.expected, config)
        except ValueError as error:
            self._fail(str(error))
        if message['state'] in ('failed','error','stopping','completed','complete','idle'):
            self._fail('Synchronized disturbance ended before execution admission')
        if message['state'] not in ('armed','starting','running','paused'):
            return False
        if not math.isclose(float(config.get('baseline_dynamics_time', float('nan'))),
                            self.context.origin_s, abs_tol=1e-9, rel_tol=0):
            self._fail('Disturbance action origin differs from the frozen execution origin')
        generations = config.get('generations', {})
        expected = dict(vehicle=self.context.vehicle_generation, arm=self.context.arm_generation)
        if generations != expected:
            self._fail('Disturbance action was armed against different reset generations')
        sequence = config.get('initial_sequence', 0)
        if isinstance(sequence,bool) or not isinstance(sequence,int) or sequence <= 0:
            self._fail('Disturbance action has no accepted initial command sequence')
        session = message.get('session_id')
        if not session:
            self._fail('Disturbance action has no session identity')
        if self.session_id is not None and session != self.session_id:
            self._fail('Disturbance action session changed during admission')
        for component, (state, stamp) in receivers.items():
            if now-stamp > self.freshness_s or now < stamp:
                if self.releasing:
                    self._fail('Disturbance receiver became stale during release')
                return False
            if int(state['generation']) != expected[component]:
                self._fail('Simulator reset during synchronized disturbance admission')
            if not state['lease_active'] or state['lease_owner'] != session:
                if self.armed:
                    self._fail('Synchronized disturbance lease lost during release')
                return False
            if state.get('accepted_session') != session or int(state.get('accepted_sequence',0)) < sequence:
                return False
            if not self.releasing and not state['paused']:
                self._fail('Physics advanced before synchronized disturbance admission')
        if not self.releasing and message['state'] != 'armed':
            self._fail('Disturbance action advanced before execution release')
        self.armed, self.session_id, self.initial_sequence = True, session, sequence
        return True

    def release(self):
        if not self.armed or self.failed:
            self._fail('Cannot release motion before disturbance admission')
        self.releasing = True
        return self.context.origin_s


class DisturbanceExecutionMonitor:
    """ROS adapter kept separate so startup invariants can be tested without ROS."""
    def __init__(self, node, prefix, expected=None, timeout_s=15.):
        from ros2_control_blue_reach_5.msg import DisturbanceState
        from simlab.msg import DisturbanceRunStatus
        from std_srvs.srv import Trigger
        from std_msgs.msg import String
        from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
        self.node, self.prefix = node, prefix
        self.start = DisturbanceExecutionStart(timeout_s=timeout_s, expected=expected)
        self.receivers = {}
        self.status = None
        self.stop_requested = False
        self.stop_future = None
        self._string_type = String
        self.request_publisher = node.create_publisher(String,f'/{prefix}/execution/disturbance_start',
            QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL,reliability=ReliabilityPolicy.RELIABLE))
        self.subscriptions = [node.create_subscription(DisturbanceState,
            f'/{prefix}/disturbance/{component}/state',
            lambda msg,c=component:self.receiver(msg,c),10) for component in ('vehicle','arm')]
        self.subscriptions.append(node.create_subscription(DisturbanceRunStatus,
            f'/{prefix}/disturbance/status',self.action_status,10))
        self.stop_client = node.create_client(Trigger, f'/{prefix}/disturbance/stop')
        self._trigger_type = Trigger

    def publish_request(self, payload):
        self.request_publisher.publish(self._string_type(data=json.dumps(payload,allow_nan=False,sort_keys=True)))

    def receiver(self, message, component):
        state = dict(paused=bool(message.paused),generation=int(message.generation),
            dynamics_time=float(message.dynamics_time),lease_active=bool(message.lease_active),
            lease_owner=message.lease_owner,accepted_session=getattr(message,'accepted_session',''),accepted_sequence=int(getattr(message,'accepted_sequence',0)))
        self.receivers[component] = (state,time.monotonic())

    def action_status(self, message):
        try:
            config = json.loads(message.configuration_json or '{}')
        except (ValueError,TypeError):
            config = {}
        self.status = (dict(state=message.state,session_id=message.session_id,configuration=config),time.monotonic())

    def begin(self, execution_id, origin_s, expected_generations=None):
        return self.start.begin(execution_id,float(origin_s),self.receivers,time.monotonic(),expected_generations)

    def ready(self):
        return self.start.ready(self.status,self.receivers,time.monotonic())

    def release(self):
        return self.start.release()

    def stop(self):
        # Only stop an action proven to belong to this monitor's execution.
        if self.stop_requested or not self.start.session_id:
            return
        self.stop_requested = True
        if self.stop_client.service_is_ready():
            self.stop_future = self.stop_client.call_async(self._trigger_type.Request())

    def close(self):
        self.stop()
        for subscription in self.subscriptions:
            self.node.destroy_subscription(subscription)
        self.node.destroy_publisher(self.request_publisher)
        if self.stop_future is not None and not self.stop_future.done():
            self.stop_future.add_done_callback(lambda _:self.node.destroy_client(self.stop_client))
        else:
            self.node.destroy_client(self.stop_client)
