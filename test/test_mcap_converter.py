"""Converter contracts: preserve causal clocks and never invent recorded inputs."""
import copy
import json
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import rosbag2_py
from control_msgs.msg import DynamicJointState
from simlab.msg import ReferenceTargets
from simlab import mcap_to_replay_profile as c


def state(t=10., *, effort=2.):
    interfaces = (*c.VEHICLE_INTERFACES, 'sim_time', 'position.x', 'position.y', 'position.z',
                  'roll', 'pitch', 'yaw', 'velocity.x', 'velocity.y', 'velocity.z',
                  'angular_velocity.x', 'angular_velocity.y', 'angular_velocity.z')
    return NS(header=NS(stamp=NS(sec=int(t), nanosec=round((t-int(t))*1e9))),
        joint_names=['robot_IOs']+[f'robot__axis_{a}' for a in c.ARM_AXES],
        interface_values=[NS(interface_names=list(interfaces), values=[effort]*6+[t]+[0.]*12)]+
            [NS(interface_names=['position','velocity','effort'],values=[.1,0.,effort]) for _ in c.ARM_AXES])


class Reader:
    def __init__(self, messages, topic='/states', type='control_msgs/msg/DynamicJointState'):
        self.messages=iter(messages);self.left=len(messages);self.topic=topic;self.type=type
    def get_all_topics_and_types(self):return [NS(name=self.topic,type=self.type)]
    def has_next(self):return self.left>0
    def read_next(self):
        self.left-=1
        return self.topic,next(self.messages),0


def extract(monkeypatch,tmp_path,messages,**kwargs):
    monkeypatch.setattr(c,'_open_reader',lambda *a:Reader(messages))
    monkeypatch.setattr(c,'deserialize_message',lambda msg,_:msg)
    return c._extract_rows(tmp_path,storage_id='mcap',topic='/states',robot_prefix='robot_',
        arm_interface='effort',sample_period=kwargs.pop('sample_period',0.),target_max_age_sec=.25,**kwargs)


def test_command_conversion_does_not_depend_on_reference_stream(monkeypatch,tmp_path):
    monkeypatch.setattr(c,'_reference_samples',Mock(side_effect=ValueError('unusable reference stream')))
    rows,_=extract(monkeypatch,tmp_path,[state(),state(10.01)])
    assert len(rows)==2 and rows[0]['vehicle_fx']==2.
    c._reference_samples.assert_not_called()


@pytest.mark.parametrize('missing',['effort','reset','joint','nonfinite'])
def test_missing_or_invalid_recorded_values_are_not_fabricated(monkeypatch,tmp_path,missing):
    msg=state()
    if missing=='effort':msg.interface_values[1].interface_names[-1]='other'
    if missing=='reset':msg.interface_values[0].interface_names[7]='other'
    if missing=='joint':msg.joint_names[-1]='other_robot_axis'
    if missing=='nonfinite':msg.interface_values[1].values[0]=float('nan')
    monkeypatch.setattr(c,'_reference_samples',lambda *a,**k:[])
    with pytest.raises(ValueError,match='missing|finite|complete'):
        extract(monkeypatch,tmp_path,[msg,state(10.01)])


@pytest.mark.parametrize('period',[0.,.1])
def test_clock_reset_is_not_sorted_or_hidden_by_downsampling(monkeypatch,tmp_path,period):
    monkeypatch.setattr(c,'_reference_samples',lambda *a,**k:[])
    with pytest.raises(ValueError,match='timestamp|clock'):
        extract(monkeypatch,tmp_path,[state(),state(10.01),state(1.)],sample_period=period)


def test_one_sample_cannot_produce_a_zero_duration_replay(monkeypatch,tmp_path):
    monkeypatch.setattr(c,'_reference_samples',lambda *a,**k:[])
    with pytest.raises(ValueError,match='two'):
        extract(monkeypatch,tmp_path,[state()])


@pytest.mark.parametrize('conflict',[False,True])
def test_identical_reference_duplicates_are_deduplicated_but_conflicts_rejected(monkeypatch,tmp_path,conflict):
    ref=NS(header=NS(stamp=NS(sec=10,nanosec=0)),ned_pose=[0.]*6,
        body_velocity=[0.]*6,body_acceleration=[0.]*6,arm_position=[0.]*5,
        arm_velocity=[0.]*5,arm_acceleration=[0.]*5)
    duplicate=copy.deepcopy(ref)
    if conflict:duplicate.arm_position[0]=1.
    later=copy.deepcopy(ref);later.header.stamp.nanosec=10_000_000
    monkeypatch.setattr(c,'_open_reader',lambda *a:Reader([ref,duplicate,later],
        c._reference_topic('robot_'),c.REFERENCE_TOPIC_TYPE))
    monkeypatch.setattr(c,'deserialize_message',lambda msg,_:msg)
    if conflict:
        with pytest.raises(ValueError,match='conflict'):
            c._reference_samples(tmp_path,storage_id='mcap',robot_prefix='robot_')
    else:
        samples=c._reference_samples(tmp_path,storage_id='mcap',robot_prefix='robot_')
        assert len(samples)==2


@pytest.mark.parametrize('option,value',[('--sample-period','nan'),('--sample-period','-1'),
    ('--target-max-age','nan'),('--target-max-age','-1'),('--repeats','0')])
def test_cli_rejects_invalid_numeric_options_before_reading_bag(monkeypatch,tmp_path,option,value):
    extractor=Mock(side_effect=AssertionError('invalid options reached extraction'))
    monkeypatch.setattr(c,'_extract_rows',extractor)
    with pytest.raises((ValueError,SystemExit)):
        c.main([str(tmp_path),'trial','--robot-prefix','robot_',option,value])
    extractor.assert_not_called()


@pytest.mark.parametrize('profile',['../escape','/tmp/escape','.','..'])
def test_profile_name_cannot_escape_output_root(monkeypatch,tmp_path,profile):
    extractor=Mock(side_effect=AssertionError('invalid profile reached extraction'))
    monkeypatch.setattr(c,'_extract_rows',extractor)
    with pytest.raises((ValueError,SystemExit)):
        c.main([str(tmp_path),profile,'--robot-prefix','robot_','--output-root',str(tmp_path/'out')])
    extractor.assert_not_called()


@pytest.mark.parametrize('conflict',[False,True])
def test_duplicate_state_clock_has_one_unambiguous_value(monkeypatch,tmp_path,conflict):
    duplicate=state(effort=3. if conflict else 2.)
    if conflict:
        with pytest.raises(ValueError,match='conflict'):
            extract(monkeypatch,tmp_path,[state(),duplicate,state(10.01)])
    else:
        rows,_=extract(monkeypatch,tmp_path,[state(),duplicate,state(10.01)])
        assert len(rows)==2


def test_window_uses_bag_clock_and_excludes_end():
    messages=[('x','before',99),('x','start',100),('x','inside',101),('x','end',102)]
    reader=Mock()
    reader.get_metadata.return_value=NS(starting_time=NS(nanoseconds=99))
    reader.has_next.side_effect=[True]*4+[False]
    reader.read_next.side_effect=messages
    assert [v[1] for v in c._window_messages(reader,1e-9,3e-9)]==['start','inside']


@pytest.mark.parametrize('mode',['hold_initial','zero_command'])
def test_inactive_subsystem_does_not_require_recorded_effort(monkeypatch,tmp_path,mode):
    messages=[state(),state(10.01)]
    for msg in messages:
        msg.interface_values[0].interface_names[0]='unused_force'
        for group in msg.interface_values[1:]:group.interface_names[-1]='unused_effort'
    rows,_=extract(monkeypatch,tmp_path,messages,vehicle_mode=mode,manipulator_mode=mode)
    assert all(row['vehicle_fx']==row['tau_axis_e']==0. for row in rows)


@pytest.mark.parametrize('existing',[False,True])
def test_failed_publication_never_leaves_a_partial_profile(monkeypatch,tmp_path,existing):
    dest=tmp_path/'profiles'/'trial'
    if existing:
        dest.mkdir(parents=True)
        (dest/'commands.csv').write_text('original commands')
        (dest/'replay.json').write_text('original manifest')
        (dest/'notes.txt').write_text('keep notes')
    monkeypatch.setattr(c,'_extract_rows',lambda *a,**k:([{'time_sec':0.},{'time_sec':1.}],{}))
    monkeypatch.setattr(c,'_replay_manifest',Mock(side_effect=RuntimeError('manifest serialization failed')))
    with pytest.raises(RuntimeError,match='serialization'):
        c.main([str(tmp_path),'trial','--robot-prefix','robot_',
                '--output-root',str(tmp_path/'profiles'),'--force'])
    if existing:
        assert (dest/'commands.csv').read_text()=='original commands'
        assert (dest/'replay.json').read_text()=='original manifest'
        assert (dest/'notes.txt').read_text()=='keep notes'
    else:
        assert not dest.exists()


@pytest.fixture
def real_bag(tmp_path):
    from control_msgs.msg import InterfaceValue
    from rclpy.serialization import serialize_message
    bag=tmp_path/'bag'
    writer=rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=str(bag),storage_id='mcap'),rosbag2_py.ConverterOptions('',''))
    reference_topic=c._reference_topic('robot_')
    for id,topic,type in [(0,'/states','control_msgs/msg/DynamicJointState'),
                          (1,reference_topic,c.REFERENCE_TOPIC_TYPE)]:
        writer.create_topic(rosbag2_py.TopicMetadata(id=id,name=topic,type=type,serialization_format='cdr'))
    for i in range(5):
        source=state(10+i*.01,effort=2.+i)
        msg=DynamicJointState()
        msg.header.stamp.sec=10;msg.header.stamp.nanosec=i*10_000_000
        msg.joint_names=source.joint_names
        msg.interface_values=[InterfaceValue(interface_names=g.interface_names,values=g.values)
                              for g in source.interface_values]
        stamp=1_000_000_000+i*10_000_000
        writer.write('/states',serialize_message(msg),stamp)
        ref=ReferenceTargets()
        ref.header=msg.header
        ref.ned_pose=[float(i)]*6;ref.body_velocity=[.2]*6;ref.body_acceleration=[.3]*6
        ref.arm_position=[float(i)]*5;ref.arm_velocity=[.4]*5;ref.arm_acceleration=[.5]*5
        writer.write(reference_topic,serialize_message(ref),stamp+1)
    writer.close()
    return bag


@pytest.mark.parametrize('vehicle,arm',[('replay_command','replay_command'),
    ('track_reference','track_reference'),('replay_command','track_reference'),
    ('track_reference','replay_command')])
def test_real_mcap_to_profile_to_cmd_replay_roundtrip(real_bag,tmp_path,vehicle,arm):
    import numpy as np
    from simlab.controllers.cmd_replay import CmdReplayController
    root=tmp_path/'profiles'
    assert c.main([str(real_bag),'trial','--robot-prefix','robot_', '--topic','/states',
        '--output-root',str(root),'--vehicle-mode',vehicle,'--manipulator-mode',arm])==0
    node=Mock()
    defaults={'cmd_replay_profile':'','cmd_replay_enabled':False,'cmd_replay_max_sim_time_step_sec':1.}
    node.get_parameter.side_effect=lambda name:NS(value=defaults[name])
    replay=CmdReplayController(node,robot_prefix='robot_')
    replay.profiles_root=root
    assert replay.load_profile('trial')
    np.testing.assert_allclose(replay.times_sec,np.arange(5)*.01,atol=1e-14)
    if vehicle=='replay_command':np.testing.assert_array_equal(replay.vehicle_commands[:,0],np.arange(5)+2.)
    else:
        np.testing.assert_array_equal(replay.vehicle_reference_pose[:,0],np.arange(5))
        np.testing.assert_array_equal(replay.vehicle_reference_acc[:,0],[.3]*5)
    if arm=='replay_command':np.testing.assert_array_equal(replay.arm_commands[:,0],np.arange(5)+2.)
    else:
        np.testing.assert_array_equal(replay.arm_reference_position[:,0],np.arange(5))
        np.testing.assert_array_equal(replay.arm_reference_acceleration[:,0],[.5]*5)
    replay.enabled=True;replay._sample_time_sec=float(replay.times_sec[3])
    assert replay.current_sample_index()==3
    assert replay.initial_manipulator_position()==[.1]*5
    manifest=json.loads((root/'trial/replay.json').read_text())
    assert manifest['source']['bag']==str(real_bag)


def test_force_preserves_extra_files_and_does_not_follow_generated_file_symlinks(tmp_path):
    dest=tmp_path/'trial';dest.mkdir()
    outside=tmp_path/'outside.csv';outside.write_text('unrelated data')
    (dest/'commands.csv').symlink_to(outside)
    (dest/'notes.txt').write_text('keep notes')
    c._publish_profile(dest,[{'time_sec':0.},{'time_sec':1.}],{'csv':'commands.csv'},force=True)
    assert outside.read_text()=='unrelated data'
    assert not (dest/'commands.csv').is_symlink()
    assert (dest/'notes.txt').read_text()=='keep notes'


def test_publication_commit_failure_restores_previous_profile(monkeypatch,tmp_path):
    from pathlib import Path
    dest=tmp_path/'trial';dest.mkdir()
    (dest/'commands.csv').write_text('original')
    rename=Path.rename
    def fail_new_profile(path,target):
        if path.name=='next':raise OSError('commit failure')
        return rename(path,target)
    monkeypatch.setattr(Path,'rename',fail_new_profile)
    with pytest.raises(OSError,match='commit failure'):
        c._publish_profile(dest,[{'time_sec':0.},{'time_sec':1.}],{},force=True)
    assert (dest/'commands.csv').read_text()=='original'
