"""Versioned active model, shared by every controller and native observer."""
from copy import deepcopy
import json
from pathlib import Path
import time

from rclpy.qos import QoSProfile,DurabilityPolicy
from ros2_control_blue_reach_5.msg import ActiveModel
from ros2_control_blue_reach_5.srv import SetActiveModel
from simlab.dynamics_profiles import (
    NominalModel, load_robot_dynamics_profile, model_arrays, model_digest,
)


def new_model(prefix, hardware, profile, mode):
    return dict(robot=prefix, hardware=hardware, revision=0, profile=deepcopy(profile),
                sha256=model_digest(profile), state_estimator=mode)


def packet(model):
    v,a,g=model_arrays(model['profile'])
    return ActiveModel(robot_prefix=model['robot'],revision=model['revision'],sha256=model['sha256'],
        state_estimator=model['state_estimator'],vehicle_parameters=v,arm_parameters=a,gripper_parameters=g,
        vehicle_hardware=model['hardware']['vehicle'], arm_hardware=model['hardware']['manipulator'])


class ModelRegistry:
    def __init__(self,backend):
        self.backend,self.node=backend,backend.node
        self.models={};self.jobs={};self.errors={};self.clients={};self.publishers={}
        self.closed=False
        self.checks={};self.last_check={}
        mode=self.node.get_parameter_or('state_estimator','kinematic_kalman')
        mode=str(getattr(mode,'value',mode))
        qos=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
        for robot in backend.robots:
            hw={part:part not in robot.simulated_components for part in ('vehicle','manipulator')}
            model = new_model(robot.prefix, hw, load_robot_dynamics_profile('dory_alpha'), mode)
            self.models[robot.prefix]=model
            self.publishers[robot.prefix]=self.node.create_publisher(ActiveModel,'/active_model/'+robot.prefix,qos)
            self.clients[robot.prefix]=[self.node.create_client(SetActiveModel,'/'+robot.prefix+'set_'+part+'_model')
                                        for part in ('vehicle','arm')]
            robot.active_model_ready=False;robot.active_model_updating=True
            robot.model_registry=self
            self._set_controllers(robot,model)
            self.jobs[robot.prefix]=dict(robot=robot,target=deepcopy(model),old=deepcopy(model),phase='waiting',
                                        initial=True,created=time.monotonic(),rollback=False,error='')
        self.timer=self.node.create_timer(.05,self.tick)

    def _set_controllers(self,robot,model):
        nominal=NominalModel.from_profile(model['profile'])
        for controller in robot.controller_instances:
            if not robot._controller_is_replay(controller):
                controller.set_model_profile(nominal)
                controller.active_model_revision=model['revision']
        robot.active_model_profile=deepcopy(model['profile'])
        robot.active_model_sha256=model['sha256']
        configuration=getattr(robot,'_whole_body_configuration',None)
        if configuration is not None:
            configuration=deepcopy(configuration)
            configuration['model_profile']=deepcopy(model['profile'])
            robot._whole_body_configuration=configuration

    def mode_for(self,robot):
        return self.models[robot.prefix]['state_estimator']

    def status(self,robot):
        m=deepcopy(self.models[robot.prefix]);job=self.jobs.get(robot.prefix)
        v,a,g=model_arrays(m['profile'])
        arm=[]
        for j in range(4):arm += [a[j]]+a[4+3*j:7+3*j]+a[16+6*j:22+6*j]+[a[40+j],a[44+j]]
        return dict(ready=robot.active_model_ready,phase=job['phase'] if job else 'active',
            error=self.errors.get(robot.prefix,''),revision=m['revision'],sha256=m['sha256'],
            state_estimator=m['state_estimator'],
            parameters=dict(vehicle=v[:27],arm=arm,gripper=g))

    def set_profile(self, robot, value):
        """Apply a nominal profile through the shared model transaction."""
        if robot.prefix in self.jobs:
            return False, 'Wait for the active model transaction to finish'
        path = Path(value).expanduser()
        profile = json.loads(path.read_text()) if path.exists() else load_robot_dynamics_profile(value)
        if 'profile' in profile:
            raise ValueError('Select a standalone nominal dynamics profile')
        current = self.models[robot.prefix]
        target = new_model(robot.prefix, current['hardware'], profile, current['state_estimator'])
        self.begin(robot, target)
        return True, 'Active model update requested; commands stopped until every consumer acknowledges the same version'

    def begin(self,robot,target):
        if robot.prefix in self.jobs:raise ValueError('Model transaction is already in progress')
        self.checks.pop(robot.prefix,None)
        robot.active_model_updating=True;robot.active_model_ready=False
        robot.execution_gate.stop();robot.stop_execution()
        self.errors.pop(robot.prefix,None)
        self.jobs[robot.prefix]=dict(robot=robot,target=target,old=deepcopy(self.models[robot.prefix]),
            phase='waiting',initial=False,created=time.monotonic(),rollback=False,error='')

    def _send(self,job,operation):
        model=packet(job['target'])
        job['futures']=[c.call_async(SetActiveModel.Request(operation=operation,model=model))
                        for c in self.clients[job['robot'].prefix]]
        job['phase']=operation;job['deadline']=time.monotonic()+5.

    def _rollback(self,job,error):
        prefix=job['robot'].prefix
        if job['rollback']:
            self.errors[prefix]='Model rollback failed; motion remains disabled: '+str(error)
            self.jobs.pop(prefix,None)
            return
        job['error']=str(error);job['rollback']=True
        target=deepcopy(job['old'])
        target['revision']=max(job['target']['revision']+1,time.time_ns()//1000)
        job['target']=target
        self._set_controllers(job['robot'],target)
        # A newer prepare supersedes a stage; an already-applying commit must
        # first finish. Failure to restore is explicit and leaves the gate shut.
        self._send(job,'prepare')

    def _check_consumers(self):
        if not hasattr(self,'checks'):self.checks={};self.last_check={}
        for robot in self.backend.robots:
            prefix=robot.prefix
            if prefix in self.jobs or not robot.active_model_ready:continue
            check=self.checks.get(prefix)
            if check:
                if not all(f.done() for f in check['futures']):
                    if time.monotonic()<check['deadline']:continue
                    problem='Active model status response timed out'
                else:
                    try:
                        expected=packet(self.models[prefix])
                        for f in check['futures']:
                            r=f.result()
                            if not r.success or r.model!=expected:raise ValueError('Native active model version changed')
                        for controller in robot.controller_instances:
                            if not robot._controller_is_replay(controller) and (controller.model_profile_sha256!=expected.sha256 or controller.active_model_revision!=expected.revision):
                                raise ValueError('Controller active model version changed')
                        problem=''
                    except Exception as error:problem=str(error)
                self.checks.pop(prefix,None);self.last_check[prefix]=time.monotonic()
                if problem:
                    self.node.get_logger().error(problem+'; stopping motion and resynchronizing the shared model')
                    self.begin(robot,deepcopy(self.models[prefix]))
                continue
            if time.monotonic()-self.last_check.get(prefix,0.)>=2.:
                self.checks[prefix]=dict(deadline=time.monotonic()+5.,futures=[
                    c.call_async(SetActiveModel.Request(operation='status')) for c in self.clients[prefix]])

    def tick(self):
        if self.closed:return
        self._check_consumers()
        for prefix,job in list(self.jobs.items()):
            robot=job['robot']
            try:
                if job['phase']=='waiting':
                    if not all(c.service_is_ready() for c in self.clients[prefix]):
                        if time.monotonic()-job['created']>90.:raise TimeoutError('Native model services are unavailable')
                        continue
                    job['target']['revision']=max(job['old']['revision']+1,time.time_ns()//1000)
                    self._send(job,'prepare');continue
                if not all(f.done() for f in job['futures']):
                    if time.monotonic()>job['deadline']:raise TimeoutError('Model '+job['phase']+' response timed out')
                    continue
                for f in job['futures']:
                    response=f.result()
                    if not response.success:raise ValueError(response.message)
                    if job['phase']=='commit' and response.model!=packet(job['target']):
                        raise ValueError('Native model readback differs from the requested version')
                if job['phase']=='prepare':
                    self._set_controllers(robot,job['target'])
                    self._send(job,'commit');continue
                model=job['target']
                self.models[prefix]=model
                # Both native consumers acknowledged this revision.
                robot.active_model_ready=True;robot.active_model_updating=False
                self.publishers[prefix].publish(packet(model))
                self.jobs.pop(prefix,None)
                if job['rollback']:self.errors[prefix]='Update rejected; previous model restored: '+job['error']
                else:
                    self.errors.pop(prefix,None)
                if hasattr(robot,'_record_controller_context'):robot._record_controller_context()
                self.node.get_logger().info(f'Active model {prefix}: revision={model["revision"]} mode={model["state_estimator"]} SHA256={model["sha256"]}')
            except Exception as error:
                if job['phase']=='waiting' or job['initial']:
                    self.errors[prefix]=str(error);self.jobs.pop(prefix,None)
                    self.node.get_logger().error('Active model initialization failed: '+str(error))
                else:
                    try:self._rollback(job,error)
                    except Exception as rollback_error:
                        self.errors[prefix]='Model update/rollback failed; motion disabled: '+str(rollback_error)
                        self.jobs.pop(prefix,None)

    def close(self):
        self.closed=True;self.timer.cancel()
        for robot in self.backend.robots:
            if robot.prefix in self.jobs:
                robot.active_model_ready=False;robot.active_model_updating=True
