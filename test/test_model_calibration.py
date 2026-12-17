import json
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
import pytest
from simlab.model_calibration import excitation_profile, configure_replay, ModelCalibration


def state():
    return dict(q=[2., 1., 1., 2.], grasper_q=[.007], pose=[0., 0., 2., .1, -.1, .3])


@pytest.mark.parametrize('subsystem', ['vehicle', 'arm', 'gripper'])
def test_excitation_starts_and_finishes_at_measured_state_inside_limits(subsystem):
    profile=excitation_profile(state(), [0.]*4, [3.]*4, subsystem)
    np.testing.assert_allclose(profile['vehicle'][[0,-1]], [state()['pose']]*2)
    np.testing.assert_allclose(profile['arm'][[0,-1]], [state()['q']+state()['grasper_q']]*2)
    assert np.all((profile['arm'][:,:4]>=0.) & (profile['arm'][:,:4]<=3.))
    for name in ('body','acceleration','arm_velocity','arm_acceleration'):
        assert np.isfinite(profile[name]).all()
        np.testing.assert_array_equal(profile[name][[0,-1]], 0.)
    if subsystem=='vehicle':
        assert np.ptp(profile['vehicle'],axis=0).min()>.1
        np.testing.assert_allclose(profile['arm'], np.tile(state()['q']+[.007], (len(profile['times']),1)))
    if subsystem=='arm':
        assert np.ptp(profile['arm'][:,:4],axis=0).min()>.5
    assert profile['validation_reference_starts_sec'] < profile['times'][-1]


def test_hardware_profile_is_smaller_and_never_synthesizes_reset_state():
    sim=excitation_profile(state(), [0.]*4,[3.]*4,'arm')
    real=excitation_profile(state(), [0.]*4,[3.]*4,'arm',True)
    np.testing.assert_allclose(real['arm'],sim['arm'])
    with pytest.raises(ValueError,match='force calibration'):
        excitation_profile(state(), [0.]*4,[3.]*4,'gripper',True)
    invalid=state();invalid['q'][0]=0.
    with pytest.raises(ValueError,match='limit'):
        excitation_profile(invalid,[0.]*4,[3.]*4,'arm')
    invalid=state();invalid['pose'][2]=0.
    with pytest.raises(ValueError,match='submerged'):
        excitation_profile(invalid,[0.]*4,[3.]*4,'vehicle')


def test_excitation_uses_existing_replay_without_overwriting_recordings():
    controller=Mock()
    controller.tool_reference_pose=np.ones((1,6))
    controller.tool_reference_velocity=np.ones((1,6))
    profile=excitation_profile(state(),[0.]*4,[3.]*4,'arm')
    configure_replay(controller,profile,'arm','example')
    assert controller.profile_name=='calibration_example'
    assert controller.subsystem_mode['vehicle']=='hold_initial'
    assert controller.subsystem_mode['manipulator']=='track_reference'
    assert not controller.recording_config['enabled']
    assert controller.repeats==1
    np.testing.assert_array_equal(controller.reset_config['vehicle']['pose'],state()['pose'])
    np.testing.assert_array_equal(controller.reset_config['manipulator']['position'],state()['q']+state()['grasper_q'])
    assert controller.tool_reference_pose is None
    assert controller.tool_reference_velocity is None
    controller.load_profile.assert_not_called()


def test_ekf_mode_cannot_start_calibration():
    node=Mock()
    node.get_parameter_or.return_value.value='disturbance_ekf'
    owner=ModelCalibration.__new__(ModelCalibration)
    owner.node=node; owner.sessions={}
    robot=SimpleNamespace(prefix='robot_1_')
    ok,message=owner.command(robot,'start','vehicle')
    assert not ok and 'kinematic_kalman' in message


def test_no_excitation_when_identifier_is_absent():
    node=Mock();node.get_parameter_or.return_value.value='kinematic_kalman'
    owner=ModelCalibration.__new__(ModelCalibration)
    owner.node=node;owner.sessions={};owner.clients={}
    client=Mock();client.service_is_ready.return_value=False
    owner.clients['robot_1_','vehicle','start']=client
    robot=SimpleNamespace(prefix='robot_1_',simulated_components={'vehicle','manipulator'},execution_gate=Mock())
    ok,message=owner.command(robot,'start','vehicle')
    assert not ok and 'Identifier unavailable' in message
    client.call_async.assert_not_called()


@pytest.mark.parametrize('subsystem,hardware', [('vehicle',False),('arm',False),('gripper',False),('vehicle',True),('arm',True)])
def test_exact_menu_profile_identifies_changed_observable_model(tmp_path,subsystem,hardware):
    from pathlib import Path
    import subprocess
    from ament_index_python.packages import get_package_prefix
    executable=Path(get_package_prefix('ros2_control_blue_reach_5'))/'lib/ros2_control_blue_reach_5/calibration_profile_check'
    if not executable.exists():
        pytest.skip('Build the optional MOSEK profile qualification executable')
    profile=excitation_profile(state(),[0.]*4,[3.]*4,subsystem,hardware)
    assert np.max(np.abs(profile['arm_velocity'][:,:4])) <= .5
    path=tmp_path/'references.csv'
    np.savetxt(path,np.column_stack([profile[k] for k in ('times','vehicle','body','acceleration','arm','arm_velocity','arm_acceleration')]),delimiter=',')
    result=subprocess.run([str(executable),subsystem,str(path)],capture_output=True,text=True,timeout=30)
    assert result.returncode==0, result.stdout+result.stderr
    assert 'accepted=1' in result.stdout


def test_calibration_reuses_explicit_feedback_controller():
    controller=Mock()
    profile=excitation_profile(state(), [0.]*4,[3.]*4,'vehicle')
    with pytest.raises(ValueError,match='requires PID'):
        configure_replay(controller,profile,'vehicle','example','InvDyn')
    controller.stop_playback.assert_not_called()


def test_parameter_metadata_matches_model_dimensions():
    from simlab.model_calibration import PARAMETER_NAMES, PARAMETER_UNITS
    for subsystem, count in [('vehicle',27),('arm',48),('gripper',3)]:
        assert len(PARAMETER_NAMES[subsystem])==count
        assert len(PARAMETER_UNITS[subsystem])==count


@pytest.mark.parametrize('ownership_changed', [False, True])
@pytest.mark.parametrize('stop_failure', [False, True])
def test_finish_restores_pid_and_replay_without_overriding_operator_changes(tmp_path, monkeypatch, ownership_changed, stop_failure):
    from concurrent.futures import Future
    from pathlib import Path
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    owner=ModelCalibration.__new__(ModelCalibration)
    owner.node=Mock();owner.backend=Mock();owner.reports={};owner.latest={}
    owner.node.context.ok.return_value=True
    if stop_failure:
        owner.backend.stop_replay.side_effect=RuntimeError('injected stop failure')
    robot=Mock(prefix='robot_1_', controller_name='PID' if ownership_changed else 'CmdReplay')
    controller=Mock(profile_name='operator_profile' if ownership_changed else 'calibration_example')
    pid=SimpleNamespace(calibration_feedback_only=True)
    pid.configuration_snapshot=lambda:dict(controller='PID',parameters=dict(calibration_feedback_only=True))
    future=Future();future.set_result(SimpleNamespace(success=True))
    profile=excitation_profile(state(),[0.]*4,[3.]*4,'vehicle')
    owner.sessions={robot.prefix:dict(id='example',subsystem='vehicle',hardware=False,
        future=future,progress=.3,profile=profile,profile_file='references.npz',profile_sha256='abc',
        pid=pid,feedback_only=True,feedback_configuration=pid.configuration_snapshot(),controller=controller,
        previous_controller='PID',feedback_controller='PID',snapshot={'profile_name':'original_profile'},
        raw_keys=['identification.time'],raw_rows=[[1.,2.,3.]])}
    stop=Mock();stop.service_is_ready.return_value=True
    owner.clients={(robot.prefix,'vehicle','stop'):stop}
    owner.publisher=Mock()
    owner.finish(robot,'cancelled','Operator cancelled')
    assert not owner.sessions
    assert pid.calibration_feedback_only is True
    assert owner.reports[robot.prefix]['validated'] is False
    assert owner.reports[robot.prefix]['state']==('failed' if stop_failure and not ownership_changed else 'cancelled')
    owner.finish(robot,'cancelled','Repeated cleanup is harmless')
    packet=np.load(owner.reports[robot.prefix]['observations_file'])
    np.testing.assert_array_equal(packet['samples'],[[1.,2.,3.]])
    stop.call_async.assert_called_once()
    if ownership_changed:
        assert controller.profile_name=='operator_profile'
        owner.backend.stop_replay.assert_not_called()
        owner.backend.set_robot_controller.assert_not_called()
        robot.stop_execution.assert_not_called()
    else:
        assert controller.profile_name=='original_profile'
        owner.backend.stop_replay.assert_called_once_with(robot)
        owner.backend.set_robot_controller.assert_called_once_with(robot,'PID')
        robot.stop_execution.assert_called_once()


def test_hybrid_calibration_requires_qualification_for_inactive_physical_hold():
    node=Mock()
    node.get_parameter_or.side_effect=lambda name,default: SimpleNamespace(value=default)
    owner=ModelCalibration.__new__(ModelCalibration);owner.node=node;owner.sessions={}
    robot=SimpleNamespace(prefix='robot_real_',simulated_components={'vehicle'},execution_gate=Mock())
    robot.execution_gate.ready.return_value=True
    ok,message=owner.command(robot,'start','vehicle')
    assert not ok and 'calibration_hardware_qualified' in message


def test_start_preserves_normal_pid_feedforward_and_rejects_later_configuration_changes():
    from concurrent.futures import Future
    from copy import deepcopy
    import time
    config=dict(controller='PID',parameters=dict(calibration_feedback_only=False,
        arm_kp=[10.,19.,19.,4.,1000.],arm_model_params=[1.,2.,3.]))
    pid=Mock(calibration_feedback_only=False)
    pid.configuration_snapshot.return_value=deepcopy(config)
    controller=Mock();robot=Mock(prefix='robot_real_')
    future=Future();future.set_result(SimpleNamespace(success=True))
    owner=ModelCalibration.__new__(ModelCalibration);owner._publish=Mock();owner.finish=Mock()
    owner.sessions={robot.prefix:dict(robot=robot,controller=controller,pid=pid,
        feedback_configuration=deepcopy(config),state='starting',future=future,
        created=time.monotonic(),profile=excitation_profile(state(),[0.]*4,[3.]*4,'arm'),
        subsystem='arm',id='test',feedback_controller='PID')}
    owner.tick()
    assert pid.calibration_feedback_only is False
    assert pid.configuration_snapshot()==config
    assert owner.sessions[robot.prefix]['state']=='collecting'
    controller.begin_sequence.assert_called_once_with(False)
    owner.finish.assert_not_called()
    changed=deepcopy(config);changed['parameters']['arm_kp'][0]=20.
    pid.configuration_snapshot.return_value=changed
    owner.tick()
    assert owner.finish.call_args.args[1]=='failed'
    assert 'PID configuration changed' in owner.finish.call_args.args[2]
