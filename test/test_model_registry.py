from concurrent.futures import Future
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from bringup.model_store import fresh_model,merge_report,model_digest,read_store,write_store
from simlab.model_registry import ModelRegistry,packet
from simlab.calibration_panel import report_text


def baseline():return json.loads((Path(__file__).parents[1]/'resource/dynamics_profiles/dory_alpha.json').read_text())


class Endpoint:
    def __init__(self,model):self.current=packet(model);self.stage=None;self.fail_commit=False
    def service_is_ready(self):return True
    def call_async(self,r):
        f=Future();ok=True;message=''
        if r.operation=='prepare':self.stage=deepcopy(r.model)
        elif r.operation=='commit':
            if self.fail_commit:self.fail_commit=False;ok=False;message='injected native rejection'
            else:
                assert r.model==self.stage
                self.current=deepcopy(r.model)
        f.set_result(SimpleNamespace(success=ok,message=message,model=deepcopy(self.current)));return f


class Controller:
    def __init__(self):self.gain=42
    def set_model_profile(self,model):self.model_profile_sha256=model.sha256


def make_registry(tmp_path,monkeypatch):
    monkeypatch.setattr(Path,'home',lambda:tmp_path)
    model=fresh_model('robot_1_',dict(vehicle=False,manipulator=False),baseline());model['revision']=1
    write_store(model)
    robot=SimpleNamespace(prefix='robot_1_',controller_instances=[Controller(),Controller()],
        _controller_is_replay=lambda c:False,execution_gate=Mock(),stop_execution=Mock(),
        active_model_ready=True,active_model_updating=False)
    owner=ModelRegistry.__new__(ModelRegistry);owner.closed=False;owner.backend=SimpleNamespace(robots=[robot]);owner.node=Mock()
    owner.models={robot.prefix:model};owner.pending={robot.prefix:{}};owner.jobs={};owner.errors={};owner.checks={};owner.last_check={}
    owner.clients={robot.prefix:[Endpoint(model),Endpoint(model)]};owner.publishers={robot.prefix:Mock()}
    owner._set_controllers(robot,model)
    return owner,robot,model


def advance(owner):
    for _ in range(12):
        owner.tick()
        if not owner.jobs:break
    assert not owner.jobs


def test_all_consumers_share_committed_model_and_persist_it(tmp_path,monkeypatch):
    owner,robot,old=make_registry(tmp_path,monkeypatch);target=deepcopy(old)
    target['profile']['vehicle']['m_x_du']*=1.8;target['sha256']=model_digest(target['profile'])
    owner.begin(robot,target)
    assert not robot.active_model_ready and robot.active_model_updating
    robot.execution_gate.stop.assert_called_once();robot.stop_execution.assert_called_once()
    advance(owner);new=owner.models[robot.prefix]
    assert robot.active_model_ready and not robot.active_model_updating
    assert all(c.model_profile_sha256==new['sha256'] and c.gain==42 for c in robot.controller_instances)
    assert all(c.current==packet(new) for c in owner.clients[robot.prefix])
    assert read_store(robot.prefix,old['hardware'])['sha256']==new['sha256']
    owner.publishers[robot.prefix].publish.assert_called_once_with(packet(new))


def test_partial_native_failure_rolls_back_every_consumer(tmp_path,monkeypatch):
    owner,robot,old=make_registry(tmp_path,monkeypatch);target=deepcopy(old)
    target['profile']['vehicle']['m_x_du']*=1.8;target['sha256']=model_digest(target['profile'])
    owner.clients[robot.prefix][1].fail_commit=True
    owner.begin(robot,target);advance(owner);rolled=owner.models[robot.prefix]
    assert rolled['sha256']==old['sha256'] and rolled['revision']>old['revision']
    assert robot.active_model_ready and not robot.active_model_updating
    assert all(c.current==packet(rolled) for c in owner.clients[robot.prefix])
    assert all(c.model_profile_sha256==old['sha256'] for c in robot.controller_instances)
    assert 'previous model restored' in owner.errors[robot.prefix]


def test_ekf_cannot_be_enabled_on_unvalidated_model(tmp_path,monkeypatch):
    owner,robot,old=make_registry(tmp_path,monkeypatch)
    ok,message=owner.command(robot,'ekf')
    assert not ok and 'Calibrate and apply' in message
    assert not owner.jobs


def test_persistence_failure_restores_every_consumer(tmp_path,monkeypatch):
    owner,robot,old=make_registry(tmp_path,monkeypatch);target=deepcopy(old)
    target['profile']['vehicle']['m_x_du']*=1.8;target['sha256']=model_digest(target['profile'])
    calls=[]
    def fail_once(*args,**kwargs):
        calls.append(True)
        if len(calls)==1:raise OSError('injected disk failure')
        return write_store(*args,**kwargs)
    monkeypatch.setattr('simlab.model_registry.write_store',fail_once)
    owner.begin(robot,target);advance(owner);rolled=owner.models[robot.prefix]
    assert rolled['sha256']==old['sha256'] and robot.active_model_ready
    assert all(c.current==packet(rolled) for c in owner.clients[robot.prefix])
    assert read_store(robot.prefix,old['hardware'])['sha256']==old['sha256']
    assert 'injected disk failure' in owner.errors[robot.prefix]


def test_unrestorable_controller_failure_keeps_motion_disabled(tmp_path,monkeypatch):
    owner,robot,old=make_registry(tmp_path,monkeypatch)
    def reject(model):raise RuntimeError('injected controller failure')
    robot.controller_instances[1].set_model_profile=reject
    owner.begin(robot,deepcopy(old));advance(owner)
    assert not robot.active_model_ready and robot.active_model_updating
    assert 'motion disabled' in owner.errors[robot.prefix]
    assert all(c.current==packet(old) for c in owner.clients[robot.prefix])


def test_calibration_blocks_model_changes(tmp_path,monkeypatch):
    owner,robot,_=make_registry(tmp_path,monkeypatch);owner.backend.model_calibration=SimpleNamespace(sessions={robot.prefix:{}})
    ok,message=owner.command(robot,'kalman')
    assert not ok and 'Finish or cancel' in message


def test_panel_distinguishes_active_and_validated_parameters():
    text=report_text(dict(state='complete',subsystem='gripper',parameter_names=['mass'],parameter_units=['kg'],
        diagnostic=dict(retained_valid=True,retained_parameters=[750.],retained_normalized_rms=.01),
        active_model=dict(revision=5,ready=True,parameters=dict(gripper=[300.]),state_estimator='kinematic_kalman')))
    assert 'ACTIVE MODEL' in text and '750' in text and '300' in text and 'Revision: 5' in text


def test_consumer_restart_stops_motion_and_resynchronizes(tmp_path,monkeypatch):
    owner,robot,old=make_registry(tmp_path,monkeypatch)
    owner.clients[robot.prefix][0].current.revision=0
    owner._check_consumers();owner._check_consumers()
    assert robot.prefix in owner.jobs
    assert not robot.active_model_ready
    robot.execution_gate.stop.assert_called_once()
    advance(owner)
    assert robot.active_model_ready
    assert all(c.current==packet(owner.models[robot.prefix]) for c in owner.clients[robot.prefix])
