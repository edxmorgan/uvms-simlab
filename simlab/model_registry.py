"""Versioned active model, shared by every controller and native observer."""
from copy import deepcopy
import json
from pathlib import Path
import time

from rclpy.qos import QoSProfile,DurabilityPolicy
from ros2_control_blue_reach_5.msg import ActiveModel
from ros2_control_blue_reach_5.srv import SetActiveModel
from bringup.model_store import (model_arrays,fresh_model,merge_report,
                                read_store,write_store,store_path)
from simlab.dynamics_profiles import NominalModel,load_robot_dynamics_profile


def packet(model):
    v,a,g=model_arrays(model['profile'])
    return ActiveModel(robot_prefix=model['robot'],revision=model['revision'],sha256=model['sha256'],
        state_estimator=model['state_estimator'],vehicle_parameters=v,arm_parameters=a,gripper_parameters=g,
        vehicle_calibrated=model['calibrated']['vehicle'],arm_calibrated=model['calibrated']['arm'],
        gripper_calibrated=model['calibrated']['gripper'],vehicle_hardware=model['hardware']['vehicle'],
        arm_hardware=model['hardware']['manipulator'],vehicle_submerged_only=model.get('vehicle_submerged_only',False))


class ModelRegistry:
    def __init__(self,backend):
        self.backend,self.node=backend,backend.node
        self.models={};self.pending={};self.jobs={};self.errors={};self.clients={};self.publishers={}
        self.closed=False
        self.checks={};self.last_check={}
        initial=self.node.get_parameter_or('initial_active_models','[]')
        initial=json.loads(getattr(initial,'value',initial))
        mode=self.node.get_parameter_or('state_estimator','kinematic_kalman')
        mode=str(getattr(mode,'value',mode))
        qos=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
        for robot in backend.robots:
            hw={part:part not in robot.simulated_components for part in ('vehicle','manipulator')}
            supplied=next((deepcopy(m) for m in initial if m['robot']==robot.prefix),None)
            model=supplied or read_store(robot.prefix,hw) or fresh_model(robot.prefix,hw,load_robot_dynamics_profile('dory_alpha'))
            model['state_estimator']=mode
            self.models[robot.prefix]=model;self.pending[robot.prefix]={}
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

    def offer_report(self,robot,report):
        # Validate identity/provenance before exposing Apply. Native prepare
        # independently checks physical admissibility of the merged model.
        merge_report(self.models[robot.prefix],report)
        self.pending[robot.prefix][report['subsystem']]=deepcopy(report)

    def status(self,robot):
        m=deepcopy(self.models[robot.prefix]);job=self.jobs.get(robot.prefix)
        v,a,g=model_arrays(m['profile'])
        arm=[]
        for j in range(4):arm += [a[j]]+a[4+3*j:7+3*j]+a[16+6*j:22+6*j]+[a[40+j],a[44+j]]
        return dict(ready=robot.active_model_ready,phase=job['phase'] if job else 'active',
            error=self.errors.get(robot.prefix,''),revision=m['revision'],sha256=m['sha256'],
            state_estimator=m['state_estimator'],calibrated=m['calibrated'],sources=m['sources'],
            store_file=str(store_path(robot.prefix,hardware=m['hardware'])),parameters=dict(vehicle=v[:27],arm=arm,gripper=g),
            pending={k:dict(report_file=r.get('report_file',''),session_id=r.get('session_id',''))
                     for k,r in self.pending[robot.prefix].items()})

    def command(self,robot,action,value='all'):
        if action=='model_status':return True,json.dumps(self.status(robot),allow_nan=False)
        if action=='import':
            paths=json.loads(value)
            if not isinstance(paths,list) or not paths:raise ValueError('Select validated calibration reports')
            reports=[json.loads(Path(p).expanduser().read_text()) for p in paths]
            # All-or-nothing import; this does not apply a model.
            for report in reports:merge_report(self.models[robot.prefix],report)
            for report in reports:self.offer_report(robot,report)
            return True,'Validated reports imported; select Apply validated models'
        if robot.prefix in self.jobs:return False,'Wait for the active model transaction to finish'
        calibration=getattr(self.backend,'model_calibration',None)
        if calibration and robot.prefix in calibration.sessions:return False,'Finish or cancel calibration before changing the active model'
        target=deepcopy(self.models[robot.prefix])
        if action=='apply':
            reports=self.pending[robot.prefix]
            selected=list(reports) if value=='all' else [value]
            if not selected or any(k not in reports for k in selected):return False,'No new validated calibration is available to apply'
            for group in selected:target=merge_report(target,reports[group])
        elif action in ('kalman','ekf'):
            target['state_estimator']='disturbance_ekf' if action=='ekf' else 'kinematic_kalman'
        elif action=='profile':
            path=Path(value).expanduser()
            profile=json.loads(path.read_text()) if path.exists() else load_robot_dynamics_profile(value)
            if 'profile' in profile:profile=profile['profile']
            target=fresh_model(robot.prefix,target['hardware'],profile)
        else:return False,'Unknown active model command'
        if target['state_estimator']=='disturbance_ekf':
            if not all(target['calibrated'].values()):return False,'Calibrate and apply vehicle, arm and gripper before enabling EKF'
            if target['hardware']['manipulator']:return False,'Physical arm EKF state feedback is not yet qualified; its active model can still be updated in Kalman mode'
        self.begin(robot,target)
        return True,'Active model update requested; commands stopped until every consumer acknowledges the same version'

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
                model['store_file']=write_store(model,expected_revision=job['old']['revision'])
                self.models[prefix]=model
                # No command can use this revision before both native commits
                # and durable persistence have succeeded.
                robot.active_model_ready=True;robot.active_model_updating=False
                self.publishers[prefix].publish(packet(model))
                self.jobs.pop(prefix,None)
                if job['rollback']:self.errors[prefix]='Update rejected; previous model restored: '+job['error']
                else:
                    self.errors.pop(prefix,None)
                    for g in list(self.pending[prefix]):
                        if model['sources'].get(g,{}).get('session_id')==self.pending[prefix][g].get('session_id'):
                            self.pending[prefix].pop(g)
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
