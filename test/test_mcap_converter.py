"""Converter contracts: preserve causal clocks and never invent recorded inputs."""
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
