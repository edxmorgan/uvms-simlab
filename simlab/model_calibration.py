"""Explicit identification sessions using the ordinary replay/control gates.

No estimator or dynamics parameter is changed here. Reports describe prediction
quality, not physical parameter uniqueness or a calibrated noise covariance.
"""
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import uuid
import hashlib
from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation
from rclpy.qos import QoSProfile, DurabilityPolicy, qos_profile_sensor_data
from control_msgs.msg import DynamicJointState
from rosidl_runtime_py.convert import message_to_ordereddict
from std_msgs.msg import String
from std_srvs.srv import Trigger
from ros2_control_blue_reach_5.msg import ArmIdentification, VehicleIdentification

VEHICLE_NAMES = ['M11', 'M22', 'M33', 'M15', 'M24', 'M42', 'M51', 'M44', 'M55', 'M66',
                 'weight', 'buoyancy', 'restoring_x', 'restoring_y', 'restoring_z'] + [
                 f'{kind}_{axis}' for kind in ('linear_drag', 'quadratic_drag')
                 for axis in ('u', 'v', 'w', 'p', 'q', 'r')]
ARM_NAMES = [f'{axis}/{parameter}' for axis in ('e', 'd', 'c', 'b')
             for parameter in ('mass', 'mx', 'my', 'mz', 'Ixx', 'Iyy', 'Izz', 'Ixy', 'Ixz', 'Iyz',
                               'viscous_friction', 'coulomb_friction')]
PARAMETER_NAMES = {'vehicle': VEHICLE_NAMES, 'arm': ARM_NAMES,
                   'gripper': ['effective_mass', 'damping', 'stiffness']}
PARAMETER_UNITS = {
    'vehicle': ['kg']*3 + ['kg m']*4 + ['kg m^2']*3 + ['N']*2 + ['N m']*3 +
               ['N s/m']*3 + ['N m s/rad']*3 + ['N s^2/m^2']*3 + ['N m s^2/rad^2']*3,
    'arm': (['kg'] + ['kg m']*3 + ['kg m^2']*6 + ['N m s/rad','N m'])*4,
    'gripper': ['kg','N s/m','N/m'],
}


def finite_json(value):
    if isinstance(value, dict):
        return {k: finite_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


@lru_cache(maxsize=1)
def task_template():
    """Read existing task references without modifying the original profile."""
    from ament_index_python.packages import get_package_share_directory
    root=Path(get_package_share_directory('simlab'))/'calibration_task'/'reference_keyframes.json'
    # During source-tree tests use the bundled asset if installation predates it.
    if not root.exists():
        source=Path(__file__).parents[1]/'resource/calibration_task/reference_keyframes.json'
        if source.exists():root=source
    data=json.loads(root.read_text())
    vehicle=np.asarray(data['vehicle'],dtype=float)
    arm=np.asarray(data['arm'],dtype=float)
    if vehicle.shape!=(11,6) or arm.shape!=(11,5):
        raise ValueError('Invalid bundled calibration task dimensions')
    for array in (vehicle,arm):
        if not np.isfinite(array).all():
            raise ValueError('Task template contains nonfinite references')
        array.setflags(write=False)
    return vehicle,arm,hashlib.sha256(root.read_bytes()).hexdigest()



def excitation_profile(state, lower, upper, subsystem, hardware=False, gripper_limits=(0., .014)):
    """Smooth task passes: transit, inspect, reach/retract and grasp cycles.

    Key poses come from the existing stabilization task. Purposeful inspection
    views and base repositioning cover otherwise-unobserved axes. There is no
    periodic dither or independent per-joint sinusoidal excitation.
    """
    if subsystem not in PARAMETER_NAMES:
        raise ValueError('Choose vehicle, arm or gripper')
    q=np.asarray(list(state['q'])+list(state['grasper_q']),dtype=float)
    pose=np.asarray(state['pose'],dtype=float)
    lower,upper=np.asarray(lower),np.asarray(upper)
    if q.shape!=(5,) or pose.shape!=(6,) or not np.isfinite(np.r_[q,pose]).all():
        raise ValueError('Calibration requires finite measured poses')
    if np.any(q[:4]<=lower) or np.any(q[:4]>=upper):
        raise ValueError('Move arm joints to an interior pose away from each limit before calibration')
    if hardware and subsystem=='gripper':
        raise ValueError('Hardware gripper calibration needs a qualified current-to-force calibration')
    source_vehicle,source_arm,template_hash=task_template()
    indices=np.linspace(0,len(source_vehicle)-1,11).round().astype(int)
    vehicle_keys=source_vehicle[indices]-source_vehicle[0]
    arm_keys=source_arm[indices]-source_arm[0]
    # Inspection viewpoints replace recorded near-zero attitude jitter.
    vehicle_keys[:,3]=[0,0,.10,.10,0,-.12,-.12,0,.08,.08,0]
    vehicle_keys[:,4]=[0,-.12,-.18,0,.12,.18,0,-.15,-.10,.08,0]
    # Reposition the arm base between two work areas, rather than dithering it.
    arm_keys[:,0]=[0,0,.35,.35,.35,-.45,-.45,-.45,-.45,0,0]
    vehicle_keys[[0,-1]]=0.;arm_keys[[0,-1]]=0.
    scale=.7 if hardware else 1.
    vehicle_keys[:,:3]*=scale
    dt,duration,split=.02,240.,120.
    times=np.arange(round(duration/dt)+1)*dt
    vehicle=np.tile(pose,(len(times),1));arm=np.tile(q,(len(times),1))
    stage_names=['ready','approach work area','inspect first view','reach/inspect',
                 'retract','transit to second area','inspect second view',
                 'reach/place','retract','return','ready']
    for start in (0.,split):
        # Later pass traverses the same useful task family in a different order.
        vk=vehicle_keys.copy();ak=arm_keys.copy()
        if start:
            vk=vk[::-1].copy();ak=ak[::-1].copy()
            vk[:,1]*=-.8;vk[:,3:5]*=-1.;ak[:,0]*=-1.
        vtargets=pose+vk;atargets=q+ak
        margin=np.minimum(.08*(upper-lower),.10)
        atargets[:,:4]=np.clip(atargets[:,:4],lower+margin,upper-margin)
        atargets[[0,-1]]=q
        if subsystem=='gripper':
            atargets[:,:4]=q[:4]
            lo,hi=sorted(gripper_limits)
            levels=np.array([0.,.85,.85,.15,.15,.65,.65,.30,.30,.5,0.])
            if start:levels=np.array([0.,.65,.65,.25,.25,.8,.8,.4,.4,.5,0.])
            atargets[:,4]=lo+(.08+.84*levels)*(hi-lo)
            atargets[[0,-1],4]=q[4]
        for segment in range(10):
            t0=start+12.*segment
            mask=(times>=t0)&(times<=t0+12.)
            # Six-second transit followed by a six-second inspection dwell.
            movement=5. if subsystem!='vehicle' else 6.
            u=np.clip((times[mask]-t0)/movement,0.,1.)
            blend=(10*u**3-15*u**4+6*u**5)[:,None]
            if subsystem=='vehicle':
                vehicle[mask]=vtargets[segment]+blend*(vtargets[segment+1]-vtargets[segment])
                ua=np.clip((times[mask]-t0)/3.,0.,1.)
                rotation_blend=(10*ua**3-15*ua**4+6*ua**5)[:,None]
                vehicle[mask,3:]=vtargets[segment,3:]+rotation_blend*(vtargets[segment+1,3:]-vtargets[segment,3:])
            else:
                arm[mask]=atargets[segment]+blend*(atargets[segment+1]-atargets[segment])
    if subsystem=='vehicle' and vehicle[:,2].min()<=.1:
        raise ValueError('Vehicle task needs submerged depth clearance')
    derivative=np.gradient(vehicle,dt,axis=0,edge_order=2)
    body=np.empty_like(vehicle)
    body[:,:3]=Rotation.from_euler('xyz',vehicle[:,3:]).inv().apply(derivative[:,:3])
    roll,pitch=vehicle[:,3],vehicle[:,4]
    rd,pd,yd=derivative[:,3],derivative[:,4],derivative[:,5]
    body[:,3]=rd-yd*np.sin(pitch)
    body[:,4]=pd*np.cos(roll)+yd*np.sin(roll)*np.cos(pitch)
    body[:,5]=-pd*np.sin(roll)+yd*np.cos(roll)*np.cos(pitch)
    acc=np.gradient(body,dt,axis=0,edge_order=2)
    arm_dot=np.gradient(arm,dt,axis=0,edge_order=2)
    arm_acc=np.gradient(arm_dot,dt,axis=0,edge_order=2)
    for array in (body,acc,arm_dot,arm_acc):array[[0,-1]]=0.
    return dict(times=times,vehicle=vehicle,body=body,acceleration=acc,arm=arm,
                arm_velocity=arm_dot,arm_acceleration=arm_acc,
                validation_reference_starts_sec=split,
                template_profile='stabilization_tracking_pid',template_sha256=template_hash,
                task_stages=np.asarray(stage_names))


def configure_replay(controller, profile, subsystem, session_id, feedback_controller="PID"):
    """Use isolated in-memory arrays; never overwrite a recorded replay profile."""
    if feedback_controller != 'PID':
        raise ValueError('Calibration requires PID feedback; other controllers are not permitted')
    controller.stop_playback()
    controller.profile_name = 'calibration_' + session_id
    controller.config_path = controller.csv_path = ''
    controller.reference_curve = None
    controller.reference_curve_path = ''
    controller.tool_reference_config = None
    controller.tool_reference_pose = None
    controller.tool_reference_velocity = None
    controller._curve_sample_cache = None
    controller.times_sec = profile['times']
    controller.duration_sec = float(profile['times'][-1])
    controller.repeats = 1
    controller.reset_config = {
        'vehicle': {'pose': profile['vehicle'][0].tolist()},
        'manipulator': {'position': profile['arm'][0].tolist()},
    }
    controller.vehicle_commands = np.zeros((len(profile['times']), 6))
    controller.arm_commands = np.zeros((len(profile['times']), 5))
    controller.vehicle_reference_pose = profile['vehicle']
    controller.vehicle_reference_vel = profile['body']
    controller.vehicle_reference_acc = profile['acceleration']
    controller.arm_reference_position = profile['arm']
    controller.arm_reference_velocity = profile['arm_velocity']
    controller.arm_reference_acceleration = profile['arm_acceleration']
    controller.subsystem_mode = dict(vehicle='track_reference' if subsystem == 'vehicle' else 'hold_initial',
                                     manipulator='track_reference' if subsystem != 'vehicle' else 'hold_initial',
                                     feedback_controller=feedback_controller)
    controller.recording_config = {'enabled': False}
    controller._recording_enabled_override = False


class ModelCalibration:
    def __init__(self, backend):
        self.backend, self.node = backend, backend.node
        self.registry=getattr(backend,"model_registry",None)
        try:
            task_template()  # Preload before interactive motion is available.
            self.template_error=''
        except (OSError,ValueError,KeyError) as error:
            self.template_error=str(error)
            self.node.get_logger().warning('Calibration task unavailable: '+str(error))
        self.sessions, self.latest, self.clients = {}, {}, {}
        self.reports = {}
        self.observations = {}
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.publisher = self.node.create_publisher(String, '/model_calibration/status', qos)
        self.subscriptions = [self.node.create_subscription(DynamicJointState, '/dynamic_joint_states',
            self._observations, qos_profile_sensor_data)]
        for robot in backend.robots:
            prefix = robot.prefix
            for subsystem in PARAMETER_NAMES:
                topic = (f'/vehicle_identification/{prefix}IOs/candidate' if subsystem == 'vehicle'
                         else f'/arm_identification/{prefix}_arm_IOs/{subsystem}')
                self.subscriptions.append(self.node.create_subscription(
                    VehicleIdentification if subsystem == 'vehicle' else ArmIdentification,
                    topic, lambda m, p=prefix, s=subsystem: self._receive(p, s, m), 10))
            for subsystem in ('vehicle', 'arm'):
                base = (f'/vehicle_identification/{prefix}IOs/' if subsystem == 'vehicle'
                        else f'/arm_identification/{prefix}_arm_IOs/')
                for action in ('start', 'stop', 'reset', 'status'):
                    self.clients[prefix, subsystem, action] = self.node.create_client(Trigger, base+action)
        self.timer = self.node.create_timer(.2, self.tick)

    def _observations(self, message):
        for name, values in zip(message.joint_names, message.interface_values):
            if name.endswith('IOs'):
                fields=dict(zip(values.interface_names,values.values))
                self.observations[name] = (time.monotonic(),fields)
                for session in self.sessions.values():
                    expected=session['robot'].prefix+('IOs' if session['subsystem']=='vehicle' else '_arm_IOs')
                    if name!=expected or session['started'] is None:
                        continue
                    if session['raw_keys'] is None:
                        session['raw_keys']=sorted(k for k in fields if k.startswith('identification.') or k=='sim_generation')
                    identity=tuple(fields.get(k) for k in ('identification.generation','identification.step','identification.time','sim_generation'))
                    if identity==session['last_raw_identity']:
                        continue
                    session['last_raw_identity']=identity
                    stamp=message.header.stamp.sec+1e-9*message.header.stamp.nanosec
                    session['raw_rows'].append([stamp,time.monotonic()]+[fields.get(k,float('nan')) for k in session['raw_keys']])

    def close(self):
        self.timer.cancel()
        for session in list(self.sessions.values()):
            self.finish(session['robot'], 'cancelled', 'Backend shutting down')

    def _receive(self, prefix, subsystem, message):
        self.latest[prefix, subsystem] = (time.monotonic(), message)

    def command(self, robot, action, subsystem='vehicle'):
        registry=getattr(self,'registry',None)
        if action in ('apply','kalman','ekf','model_status','import','profile'):
            if registry is None:return False,'Active model registry is unavailable'
            return registry.command(robot,action,subsystem)
        if action == 'status':
            return True, json.dumps(self.status(robot), allow_nan=False)
        if action == 'cancel':
            session = self.sessions.get(robot.prefix)
            if not session:
                return False, 'No calibration is active'
            self.finish(robot, 'cancelled', 'Cancelled by operator')
            return True, 'Calibration cancelled; commands stopped'
        if action=='start' and getattr(self,'template_error',''):
            return False, 'Calibration task unavailable: '+self.template_error
        if action != 'start' or subsystem not in PARAMETER_NAMES:
            return False, 'Use calibration_start with name vehicle, arm or gripper'
        if robot.prefix in self.sessions:
            return False, 'A calibration is already active for this robot'
        selection=self.node.get_parameter_or('state_estimator', 'kinematic_kalman')
        estimator = registry.mode_for(robot) if registry else str(getattr(selection,'value',selection))
        if estimator != 'kinematic_kalman':
            return False, 'Choose Model Calibration -> Use kinematic Kalman (state_estimator:=kinematic_kalman) before calibration'
        if not robot.execution_gate.ready():
            return False, 'Release simulation and wait for fresh feedback and active command controllers'
        part = 'vehicle' if subsystem == 'vehicle' else 'manipulator'
        hardware = part not in robot.simulated_components
        # Both components receive PID commands (task or measured-pose hold).
        physical_components={'vehicle','manipulator'}-set(robot.simulated_components)
        if physical_components:
            setting=self.node.get_parameter_or('calibration_hardware_qualified', False)
            qualification = bool(getattr(setting,'value',setting))
            if not qualification:
                return False, ('Set calibration_hardware_qualified:=true only for a prepared calibration setup: '
                               'vehicle in water with fresh DVL and calibrated thrust; arm fixed-base with calibrated torque')
        if subsystem=='arm' and 'manipulator' in robot.simulated_components:
            locks=self.node.get_parameter_or('arm_joint_locks',True)
            if bool(getattr(locks,'value',locks)):
                return False, ('Arm calibration requires free joint motion: launch arm_joint_locks:=false '
                               'to release the artificial simulation brakes; locked reactions are unmeasured')
        group = 'vehicle' if subsystem == 'vehicle' else 'arm'
        client = self.clients[robot.prefix, group, 'start']
        if not client.service_is_ready():
            return False, 'Identifier unavailable; build the optional MOSEK identifiers first'
        latest = self.latest.get((robot.prefix, subsystem))
        if latest is None or time.monotonic()-latest[0] > 3.:
            return False, 'Identifier diagnostics are unavailable or stale'
        if latest[1].status in ('awaiting_configuration_confirmation', 'solver_unavailable', 'checking_solver'):
            return False, f'Identifier not ready: {latest[1].status}; {latest[1].detail}'
        gpio=robot.prefix+('IOs' if subsystem=='vehicle' else '_arm_IOs')
        observed=self.observations.get(gpio)
        if observed is None or time.monotonic()-observed[0]>.5:
            return False, 'Fresh raw identification observations are required before excitation'
        field='identification.valid' if subsystem=='vehicle' else 'identification.supported'
        if observed[1].get(field)!=1.:
            return False, ('Identification setup is unsupported: vehicle needs zero current, uncoupled dynamics, '
                           'no contact/injection and submerged effort control; arm needs zero payload, '
                           'uncoupled dynamics and no Stribeck friction')
        controller = self.backend._cmd_replay_controller(robot)
        if controller is None or robot._replay_is_active():
            return False, 'Stop the current execution before calibration'
        feedback_controller=(controller.feedback_controller_name()
                             if robot.controller_name=='CmdReplay' else robot.controller_name)
        if feedback_controller != 'PID':
            return False, 'Select your tuned PID for calibration; model-based controllers are not permitted'
        feedback=robot.controller_instance(feedback_controller)
        if feedback is None or robot._controller_is_replay(feedback):
            return False, 'Choose a feedback controller before starting calibration'
        profile = excitation_profile(robot.get_state(), robot.ik_joint_lower, robot.ik_joint_upper,
                                     subsystem, hardware, (robot.arm.grasper_closed_position, robot.arm.grasper_open_position))
        if np.any(np.max(np.abs(profile['arm_velocity'][:,:4]),axis=0) > robot.ik_joint_velocity):
            return False, 'Excitation exceeds URDF joint velocity limits; choose a different interior pose/profile'
        session_id = uuid.uuid4().hex
        directory = Path.home()/'ros_ws'/'calibrations'/robot.prefix
        directory.mkdir(parents=True, exist_ok=True)
        profile_file=directory/f'{session_id}_excitation.npz'
        np.savez_compressed(profile_file, **profile)
        profile_hash=hashlib.sha256(profile_file.read_bytes()).hexdigest()
        # Preserve the complete replay configuration and arrays for restoration.
        modified = set(controller.configuration_fields) | {
            'reference_curve', 'tool_reference_pose', 'tool_reference_velocity',
            '_curve_sample_cache', 'times_sec', 'duration_sec',
            'vehicle_commands', 'arm_commands', 'vehicle_reference_pose',
            'vehicle_reference_vel', 'vehicle_reference_acc', 'arm_reference_position',
            'arm_reference_velocity', 'arm_reference_acceleration', '_recording_enabled_override'}
        snapshot = {k: deepcopy(getattr(controller, k)) for k in modified if hasattr(controller, k)}
        session = dict(id=session_id, subsystem=subsystem, hardware=hardware,
                       state='starting', detail='Starting identifier', created=time.monotonic(),
                       controller=controller, snapshot=snapshot, profile=profile,
                       robot=robot, previous_controller=robot.controller_name, feedback_controller=feedback_controller,
                       pid=feedback, feedback_configuration=finite_json(feedback.configuration_snapshot()),
                       feedback_only=bool(getattr(feedback,'calibration_feedback_only',False)),
                       profile_file=str(profile_file), profile_sha256=profile_hash,
                       raw_keys=None, raw_rows=[], last_raw_identity=None,
                       progress=0., future=client.call_async(Trigger.Request()), started=None,
                       last_progress=time.monotonic(), last_elapsed=-1., previous_epoch=int(latest[1].epoch))
        self.sessions[robot.prefix] = session
        self.reports.pop(robot.prefix, None)
        self._publish(robot)
        return True, f'Calibration session {session_id} requested; {subsystem}, 240 seconds'

    def status(self, robot):
        result=self._session_status(robot)
        registry=getattr(self,"registry",None)
        if registry:result["active_model"]=registry.status(robot)
        return result

    def _session_status(self, robot):
        session = self.sessions.get(robot.prefix)
        if not session:
            return self.reports.get(robot.prefix, dict(state='idle', robot=robot.prefix,
                                                       detail='Select a subsystem to calibrate'))
        result = dict(state=session['state'], detail=session['detail'], session_id=session['id'],
                      subsystem=session['subsystem'], robot=robot.prefix,
                      progress=session['progress'], hardware=session['hardware'],
                      estimator='kinematic_kalman', model_applied=False, feedback_controller=session['feedback_controller'],
                      validation_reference_starts_sec=session['profile']['validation_reference_starts_sec'])
        latest = self.latest.get((robot.prefix, session['subsystem']))
        if latest:
            result['diagnostic'] = finite_json(message_to_ordereddict(latest[1]))
            result['parameter_names'] = PARAMETER_NAMES[session['subsystem']]
            result['parameter_units'] = PARAMETER_UNITS[session['subsystem']]
        return result

    def _publish(self, robot):
        if not self.node.context.ok():
            return
        self.publisher.publish(String(data=json.dumps(self.status(robot), allow_nan=False)))

    def tick(self):
        for prefix, session in list(self.sessions.items()):
            robot, controller = session['robot'], session['controller']
            try:
                if finite_json(session['pid'].configuration_snapshot()) != session['feedback_configuration']:
                    raise ValueError('PID configuration changed during calibration; start a new session with the selected configuration')
                if session['state'] == 'starting':
                    future = session['future']
                    if not future.done():
                        if time.monotonic()-session['created'] > 8.:
                            raise ValueError('Identifier start service timed out; excitation never started')
                        continue
                    response = future.result()
                    if not response.success:
                        raise ValueError(response.message)
                    session['pid'].reset_controller_state()
                    configure_replay(controller, session['profile'], session['subsystem'], session['id'], session['feedback_controller'])
                    robot.abrupt_planner_stop()
                    robot._zero_teleop_commands()
                    if not robot.activate_cmd_replay_controller() or not controller.begin_sequence(False):
                        raise ValueError('Calibration replay could not start')
                    controller.mark_reset_succeeded()
                    session['state'], session['detail'] = 'collecting', 'Running task references and fitting candidates'
                    session['started'] = time.monotonic()
                else:
                    if controller.profile_name != 'calibration_'+session['id'] or robot.controller_name != 'CmdReplay':
                        raise ValueError('Command ownership changed; calibration cancelled')
                    playback = controller.playback_status()
                    if playback in ('error', 'stopped', 'no_csv'):
                        raise ValueError(f'Excitation stopped ({playback})')
                    elapsed = float(controller.execution_snapshot()['elapsed_sec'])
                    session['progress'] = min(1., elapsed/controller.duration_sec)
                    if elapsed > session['last_elapsed']:
                        session['last_progress'], session['last_elapsed'] = time.monotonic(), elapsed
                    if time.monotonic()-session['last_progress'] > 10.:
                        raise ValueError('Excitation clock stopped advancing')
                    latest = self.latest.get((prefix, session['subsystem']))
                    if latest is None or time.monotonic()-latest[0] > 3.:
                        raise ValueError('Identifier diagnostics stopped arriving')
                    gpio=prefix+('IOs' if session['subsystem']=='vehicle' else '_arm_IOs')
                    observation=self.observations.get(gpio)
                    if observation is None or time.monotonic()-observation[0]>.5:
                        raise ValueError('Raw identification observations stopped arriving')
                    if session['subsystem']!='vehicle' and observation[1].get('identification.supported')!=1.:
                        raise ValueError('Arm calibration assumptions changed; evidence invalidated')
                    diagnostic = latest[1]
                    if int(diagnostic.epoch) <= session['previous_epoch']:
                        if time.monotonic()-session['started'] > 5.:
                            raise ValueError('Identifier did not start a new evidence epoch')
                        continue
                    if elapsed >= session['profile']['validation_reference_starts_sec']:
                        session['state'] = 'validating'
                        session['detail'] = 'Later task pass checks independent prediction quality'
                    if diagnostic.status in ('solver_unavailable', 'fit failed'):
                        raise ValueError(f'Identification failed: {diagnostic.detail}')
                    if playback == 'complete':
                        self.finish(robot, 'complete' if diagnostic.retained_valid else 'unvalidated',
                                    'Validated model available' if diagnostic.retained_valid else
                                    'Excitation completed without a validated model; inspect rank, residuals and detail')
                        continue
                self._publish(robot)
            except Exception as error:
                self.finish(robot, 'failed', str(error))

    def finish(self, robot, state, detail):
        session = self.sessions.pop(robot.prefix, None)
        if session is None:
            return
        if not session['future'].done():
            session['future'].cancel()
        report = dict(schema_version=1, state=state, detail=detail, robot=robot.prefix,
                      session_id=session['id'], subsystem=session['subsystem'],
                      hardware=session['hardware'], estimator='kinematic_kalman', model_applied=False,
                      model_free_control=session.get('feedback_only',False),
                      feedback_configuration=session.get('feedback_configuration',{}),
                      feedback_configuration_preserved=True,
                      identification_state_source='raw_sensor_observations',
                      identification_input_source=('measured_motor_current_to_torque'
                          if session['hardware'] and session['subsystem']=='arm' else 'applied_actuator_input'),
                      feedback_controller=session['feedback_controller'],
                      completed_at=datetime.now(timezone.utc).isoformat(), progress=session['progress'],
                      profile_file=session['profile_file'], profile_sha256=session['profile_sha256'],
                      profile_duration_sec=float(session['profile']['times'][-1]),
                      validation_reference_starts_sec=session['profile']['validation_reference_starts_sec'],
                      template_profile=session['profile']['template_profile'],
                      template_sha256=session['profile']['template_sha256'],
                      parameter_names=PARAMETER_NAMES[session['subsystem']],
                      parameter_units=PARAMETER_UNITS[session['subsystem']],
                      limitations='Prediction validation is not parameter uniqueness or statistical confidence. '
                                  'Arm link inertial parameters and submerged weight/buoyancy include nonunique representatives.')
        latest = self.latest.get((robot.prefix, session['subsystem']))
        if latest:
            report['diagnostic'] = finite_json(message_to_ordereddict(latest[1]))
        report['validated'] = state == 'complete' and bool(latest and latest[1].retained_valid)
        cleanup_errors=[]
        def attempt(label, action):
            try:
                action()
                return True
            except Exception as error:
                cleanup_errors.append(f'{label}: {error}')
                return False
        controller = session['controller']
        owns_profile=controller.profile_name=='calibration_'+session['id']
        owns_commands=owns_profile and robot.controller_name=='CmdReplay'
        report['feedback_configuration_sha256']=hashlib.sha256(json.dumps(
            report['feedback_configuration'],sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
        if finite_json(session['pid'].configuration_snapshot()) != report['feedback_configuration']:
            report.update(state='failed',validated=False,feedback_configuration_preserved=False,
                          detail=detail+'; PID configuration changed during calibration')
        # Stop playback before restoring replay ownership, even if ROS teardown fails.
        playback_stopped=not owns_commands
        if owns_profile:
            playback_stopped=attempt('stop playback', controller.stop_playback)
        if owns_commands and self.node.context.ok():
            playback_stopped=attempt('stop replay commands', lambda: self.backend.stop_replay(robot)) or playback_stopped
            attempt('stop execution', robot.stop_execution)
        if owns_profile:
            for key, value in session['snapshot'].items():
                attempt('restore replay '+key, lambda k=key,v=value: setattr(controller,k,v))
            attempt('stop restored profile', controller.stop_playback)
        if owns_commands and self.node.context.ok():
            attempt('restore controller', lambda: self.backend.set_robot_controller(robot,session['previous_controller']))
        group = 'vehicle' if session['subsystem'] == 'vehicle' else 'arm'
        client = self.clients[robot.prefix, group, 'stop']
        if self.node.context.ok() and client.service_is_ready():
            attempt('stop identifier', lambda: client.call_async(Trigger.Request()))
        if cleanup_errors:
            report.update(state='failed',validated=False,detail=detail+'; cleanup failed: '+'; '.join(cleanup_errors))
        directory = Path.home()/'ros_ws'/'calibrations'/robot.prefix
        path = directory/f"{session['id']}.json"
        report['report_file'] = str(path)
        observations=directory/f"{session['id']}_observations.npz"
        try:
            directory.mkdir(parents=True, exist_ok=True)
            keys=['ros_stamp_sec','steady_receipt_sec']+(session['raw_keys'] or [])
            rows=np.asarray(session['raw_rows'],dtype=float).reshape((-1,len(keys)))
            np.savez_compressed(observations,fields=np.asarray(keys),samples=rows)
            report['observations_file']=str(observations)
            report['observations_sha256']=hashlib.sha256(observations.read_bytes()).hexdigest()
        except (OSError,ValueError) as error:
            report.update(state='failed',validated=False,detail=f'Observation save failed: {error}')
        try:
            with path.open('x') as stream:
                json.dump(report, stream, indent=2, allow_nan=False)
        except (OSError,ValueError) as error:
            report.update(state='failed', validated=False, detail=f'Report save failed: {error}')
            self.node.get_logger().error(report['detail'])
        self.reports[robot.prefix] = report
        registry=getattr(self,'registry',None)
        if registry and report['validated']:
            registry.offer_report(robot,report)
        self._publish(robot)
        self.node.get_logger().info(f'Calibration {state}: {detail}; report {path}')
