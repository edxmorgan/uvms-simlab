from concurrent.futures import Future
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from simlab.dynamics_profiles import model_digest
from simlab.model_registry import ModelRegistry, new_model, packet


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


def make_registry():
    model = new_model('robot_1_', dict(vehicle=False, manipulator=False), baseline(), 'kinematic_kalman')
    model['revision'] = 1
    robot=SimpleNamespace(prefix='robot_1_',controller_instances=[Controller(),Controller()],
        _controller_is_replay=lambda c:False,execution_gate=Mock(),stop_execution=Mock(),
        active_model_ready=True,active_model_updating=False)
    owner=ModelRegistry.__new__(ModelRegistry);owner.closed=False;owner.backend=SimpleNamespace(robots=[robot]);owner.node=Mock()
    owner.models={robot.prefix:model};owner.jobs={};owner.errors={};owner.checks={};owner.last_check={}
    owner.clients={robot.prefix:[Endpoint(model),Endpoint(model)]};owner.publishers={robot.prefix:Mock()}
    owner._set_controllers(robot,model)
    return owner,robot,model


def advance(owner):
    for _ in range(12):
        owner.tick()
        if not owner.jobs:break
    assert not owner.jobs


def test_set_model_service_updates_all_consumers(tmp_path):
    from simlab.controller_configuration import controller_configuration

    owner, robot, old = make_registry()
    robot.model_registry = owner
    robot.status = 'active'
    robot.sim_reset_hold = False
    robot.execution_gate.paused_components = {'vehicle', 'manipulator'}
    robot.execution_gate.authorized = False
    robot.execution_gate.releasing = False
    robot.controller_instance = lambda name: robot.controller_instances[0] if name == 'PID' else None
    profile = deepcopy(old['profile'])
    profile['vehicle']['m_x_du'] *= 1.8
    path = tmp_path / 'profile.json'
    path.write_text(json.dumps({'profile': profile}))
    with pytest.raises(ValueError, match='standalone nominal dynamics profile'):
        controller_configuration(robot, SimpleNamespace(
            operation='set_model', controller_name='PID', model_profile=str(path)))
    robot.execution_gate.stop.assert_not_called()

    path.write_text(json.dumps(profile))

    response = json.loads(controller_configuration(robot, SimpleNamespace(
        operation='set_model', controller_name='PID', model_profile=str(path))))
    assert response['pending']
    assert not robot.active_model_ready and robot.active_model_updating
    robot.execution_gate.stop.assert_called_once();robot.stop_execution.assert_called_once()
    advance(owner);new=owner.models[robot.prefix]
    assert robot.active_model_ready and not robot.active_model_updating
    assert all(c.model_profile_sha256==new['sha256'] and c.gain==42 for c in robot.controller_instances)
    assert all(c.current==packet(new) for c in owner.clients[robot.prefix])
    assert new['sha256']==model_digest(profile)
    owner.publishers[robot.prefix].publish.assert_called_once_with(packet(new))


def test_partial_native_failure_rolls_back_every_consumer():
    owner,robot,old=make_registry();target=deepcopy(old)
    target['profile']['vehicle']['m_x_du']*=1.8;target['sha256']=model_digest(target['profile'])
    owner.clients[robot.prefix][1].fail_commit=True
    owner.begin(robot,target);advance(owner);rolled=owner.models[robot.prefix]
    assert rolled['sha256']==old['sha256'] and rolled['revision']>old['revision']
    assert robot.active_model_ready and not robot.active_model_updating
    assert all(c.current==packet(rolled) for c in owner.clients[robot.prefix])
    assert all(c.model_profile_sha256==old['sha256'] for c in robot.controller_instances)
    assert 'previous model restored' in owner.errors[robot.prefix]


def test_unrestorable_controller_failure_keeps_motion_disabled():
    owner,robot,old=make_registry()
    def reject(model):raise RuntimeError('injected controller failure')
    robot.controller_instances[1].set_model_profile=reject
    owner.begin(robot,deepcopy(old));advance(owner)
    assert not robot.active_model_ready and robot.active_model_updating
    assert 'motion disabled' in owner.errors[robot.prefix]
    assert all(c.current==packet(old) for c in owner.clients[robot.prefix])


def test_consumer_restart_stops_motion_and_resynchronizes():
    owner,robot,old=make_registry()
    owner.clients[robot.prefix][0].current.revision=0
    owner._check_consumers();owner._check_consumers()
    assert robot.prefix in owner.jobs
    assert not robot.active_model_ready
    robot.execution_gate.stop.assert_called_once()
    advance(owner)
    assert robot.active_model_ready
    assert all(c.current==packet(owner.models[robot.prefix]) for c in owner.clients[robot.prefix])
