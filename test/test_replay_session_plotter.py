import json

import pytest

from simlab.replay_session_plotter import load_session_frame, resolve_session_path


def test_replay_samples_roundtrip_through_mcap(tmp_path):
    import rosbag2_py
    from rclpy.serialization import serialize_message
    from std_msgs.msg import String
    from simlab.bag_recorder import BagRecorder

    path = tmp_path / 'session' / 'mcap'
    path.parent.mkdir()
    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=str(path), storage_id='mcap'),
                rosbag2_py.ConverterOptions('', ''))
    topic = '/robot_1_/replay/session'
    assert topic in [spec.name for spec in BagRecorder._controller_trace_topic_specs(['robot_1_'])]
    writer.create_topic(rosbag2_py.TopicMetadata(id=0, name=topic,
                        type='std_msgs/msg/String', serialization_format='cdr'))
    for index, replay_id in ((1, 'run1'), (2, 'run2'), (2, 'run3')):
        event = dict(schema='simlab.replay_session.v1', event='sample',
                     robot_prefix='robot_1_', profile='tracking', pass_index=index, replay_id=replay_id,
                     row=dict(sim_time_sec=float(index), vehicle_x=.1 * index))
        writer.write(topic, serialize_message(String(data=json.dumps(event))), index)
    writer.close()
    assert resolve_session_path(path.parent) == path
    with pytest.raises(ValueError, match='Multiple replay passes'):
        load_session_frame(path)
    with pytest.raises(ValueError, match='Multiple replay passes'):
        load_session_frame(path, robot_prefix='robot_1_', pass_index=2)
    frame = load_session_frame(path, robot_prefix='robot_1_', pass_index=2, replay_id='run2')
    assert frame.to_dict('records') == [dict(sim_time_sec=2., vehicle_x=.2)]
    with pytest.raises(ValueError, match='No matching replay samples'):
        load_session_frame(path, robot_prefix='other')


def test_explicit_historical_csv_can_still_be_read(tmp_path):
    path = tmp_path / 'old.csv'
    path.write_text('sim_time_sec,vehicle_x\n1,0.25\n')
    assert load_session_frame(path).vehicle_x.tolist() == [.25]
