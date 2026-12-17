from simlab.bag_recorder import BagRecorder
from rclpy.qos import QoSDurabilityPolicy, QoSReliabilityPolicy
import pytest


@pytest.fixture
def owned_recorder(tmp_path, monkeypatch):
    import rclpy
    monkeypatch.setenv('ROS_DOMAIN_ID', '123')
    rclpy.init()
    recorder = None
    try:
        recorder = BagRecorder([], bag_base_dir=str(tmp_path))
        yield recorder
    finally:
        if recorder is not None:
            recorder.destroy_node()
        rclpy.shutdown()


def session_request(recorder, command, session_id='', **clock):
    from simlab.srv import RecordingSession
    return recorder.session_callback(RecordingSession.Request(
        command=command, session_id=session_id, **clock), RecordingSession.Response())


def test_owned_recorder_rejects_foreign_and_empty_session_ids(owned_recorder):
    recorder = owned_recorder
    first = session_request(recorder, 'start', 'owner-a')
    assert first.success and first.recording and first.session_id == 'owner-a'
    again = session_request(recorder, 'start', 'owner-a')
    assert again.success and again.bag_dir == first.bag_dir
    for command in ('start', 'stop'):
        rejected = session_request(recorder, command, 'owner-b')
        assert not rejected.success and rejected.session_id == 'owner-a'
    assert not session_request(recorder, 'start', '').success
    assert not session_request(recorder, 'stop', '').success
    stopped = session_request(recorder, 'stop', 'owner-a')
    assert stopped.success and not stopped.recording and stopped.session_id == ''
    assert stopped.recorder_id == first.recorder_id
    assert session_request(recorder, 'start', 'owner-c').success
    assert session_request(recorder, 'stop', 'owner-c').success


def test_cancel_before_start_prevents_delayed_or_retried_start(owned_recorder):
    recorder = owned_recorder
    assert session_request(recorder, 'stop', 'late-owner').success
    late = session_request(recorder, 'start', 'late-owner')
    assert not late.success and not late.recording
    assert session_request(recorder, 'start', 'fresh-owner').success
    assert session_request(recorder, 'stop', 'fresh-owner').success
    assert not session_request(recorder, 'start', 'fresh-owner').success


def test_writer_failure_releases_owner_and_persists_error_status(owned_recorder):
    from unittest.mock import Mock
    from std_msgs.msg import String
    recorder = owned_recorder
    assert session_request(recorder, 'start', 'failed-owner').success
    recorder.writer = Mock()
    recorder.writer.write.side_effect = RuntimeError('disk full')
    recorder._make_write_cb('/recording/video_sync')(String(data='sample'))
    status = recorder._status()
    assert not status['recording'] and status['session_id'] == ''
    assert 'disk full' in status['error']
    assert recorder._session_cancelled('failed-owner')


def test_stop_retains_ownership_and_failure_until_explicit_close_succeeds(owned_recorder):
    from unittest.mock import Mock
    recorder = owned_recorder
    assert session_request(recorder, 'start', 'closing-owner').success
    real_writer = recorder.writer
    writer = Mock(wraps=real_writer)
    attempts = []
    def close():
        attempts.append(True)
        if len(attempts) == 1:
            raise RuntimeError('flush failed')
        real_writer.close()
    writer.close.side_effect = close
    recorder.writer = writer
    failed = session_request(recorder, 'stop', 'closing-owner')
    assert not failed.success and not failed.recording
    assert failed.session_id == 'closing-owner'
    assert recorder.writer is writer and 'flush failed' in recorder._status()['error']
    assert not recorder.stop_recording('')[0]
    assert not session_request(recorder, 'start', 'new-owner').success
    retried = session_request(recorder, 'stop', 'closing-owner')
    assert retried.success and retried.session_id == '' and recorder.writer is None
    assert recorder._status()['error'] == ''


def test_cancellations_have_bounded_retention(owned_recorder, monkeypatch):
    recorder = owned_recorder
    now = [100.0]
    monkeypatch.setattr('simlab.bag_recorder.time.monotonic', lambda: now[0])
    for index in range(1025):
        recorder._cancel_session(str(index))
    assert len(recorder._cancelled_sessions) == 1024
    assert not recorder._session_cancelled('0')
    assert recorder._session_cancelled('1024')
    now[0] = 401
    assert not recorder._session_cancelled('1024')
    recorder._cancel_session('new')
    assert list(recorder._cancelled_sessions) == ['new']


def test_session_admission_requires_matching_clock_configuration(owned_recorder):
    recorder = owned_recorder
    status = session_request(recorder, 'status')
    assert status.success and status.ros_time_ns > 0 and status.wall_time_ns > 0
    assert status.monotonic_time_ns > 0 and status.recorder_id
    mismatch = session_request(recorder, 'start', 'clock-owner',
        clock_type=status.clock_type, use_sim_time=not status.use_sim_time)
    assert not mismatch.success and not mismatch.recording
    accepted = session_request(recorder, 'start', 'clock-owner',
        clock_type=status.clock_type, use_sim_time=status.use_sim_time)
    assert accepted.success


def test_recorder_preserves_source_simulation_clock():
    specs = BagRecorder._clock_topic_specs()
    assert len(specs) == 1
    assert specs[0].name == '/clock' and specs[0].type_str == 'rosgraph_msgs/msg/Clock'
    assert specs[0].qos_depth.reliability == QoSReliabilityPolicy.BEST_EFFORT


def test_heartbeat_runs_when_simulation_clock_is_paused(owned_recorder):
    import json
    import time
    from unittest.mock import Mock
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.parameter import Parameter
    recorder = owned_recorder
    assert recorder.set_parameters([Parameter('use_sim_time', value=True)])[0].successful
    assert recorder.get_clock().now().nanoseconds == 0
    recorder._status_publisher = Mock()
    executor = SingleThreadedExecutor()
    executor.add_node(recorder)
    try:
        deadline = time.monotonic()+2
        while time.monotonic() < deadline and not recorder._status_publisher.publish.called:
            executor.spin_once(timeout_sec=.05)
        assert recorder._status_publisher.publish.called
        status = json.loads(recorder._status_publisher.publish.call_args.args[0].data)
        assert status['use_sim_time'] and status['ros_time_ns'] == 0
        assert status['monotonic_time_ns'] > 0
    finally:
        executor.shutdown()


def test_bag_recorder_records_dynamic_obstacle_topics_with_transient_local_qos():
    specs = BagRecorder._dynamic_obstacle_topic_specs()
    by_name = {spec.name: spec for spec in specs}

    assert "/dynamic_obstacles" in by_name
    assert "/dynamic_obstacle_markers" in by_name
    assert by_name["/dynamic_obstacles"].type_str == "ros2_control_blue_reach_5/msg/DynamicObstacleArray"
    assert by_name["/dynamic_obstacle_markers"].type_str == "visualization_msgs/msg/MarkerArray"

    for topic_name in ("/dynamic_obstacles", "/dynamic_obstacle_markers"):
        qos = by_name[topic_name].qos_depth
        assert qos.durability == QoSDurabilityPolicy.TRANSIENT_LOCAL
        assert qos.reliability == QoSReliabilityPolicy.RELIABLE


def test_bag_recorder_disturbance_topics_are_per_robot():
    specs = BagRecorder._disturbance_topic_specs(['robot_1_', 'robot_2_'])
    by_name = {spec.name: spec for spec in specs}
    assert len(by_name) == 12
    for prefix in ('robot_1_', 'robot_2_'):
        base = f'/{prefix}/disturbance/'
        assert by_name[base+'command'].type_str.endswith('/DisturbanceCommand')
        assert by_name[base+'vehicle/state'].type_str.endswith('/DisturbanceState')
        assert by_name[base+'arm/state'].type_str.endswith('/DisturbanceState')
        assert by_name[base+'status'].type_str == 'simlab/msg/DisturbanceRunStatus'
        assert by_name[base+'task_wrench'].type_str == 'geometry_msgs/msg/WrenchStamped'


def test_standard_mcap_roundtrip_preserves_injection_and_estimates(tmp_path, monkeypatch):
    import time
    import rclpy
    import rosbag2_py
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.serialization import deserialize_message
    from control_msgs.msg import DynamicJointState, InterfaceValue
    from geometry_msgs.msg import WrenchStamped
    from ros2_control_blue_reach_5.msg import DisturbanceCommand, DisturbanceState
    from simlab.msg import DisturbanceRunStatus, TaskWrenchEstimate
    from simlab.bag_recorder import TopicSpec

    # Isolated graph: this test records synthetic messages, never drives a simulator.
    monkeypatch.setenv('ROS_DOMAIN_ID', '121')
    rclpy.init()
    recorder = BagRecorder([TopicSpec('dynamic_joint_states', DynamicJointState,
        'control_msgs/msg/DynamicJointState')], bag_base_dir=str(tmp_path))
    publisher = Node('test_standard_disturbance_recording')
    executor = SingleThreadedExecutor()
    executor.add_node(recorder)
    executor.add_node(publisher)
    base = '/robot_1_/disturbance/'
    command = DisturbanceCommand(sequence=7, session_id='recording-test')
    command.body_wrench.force.x = .3
    vehicle = DisturbanceState(component='vehicle', dynamics_time=2., step=400)
    vehicle.applied_body_wrench.force.x = .3
    arm = DisturbanceState(component='arm', dynamics_time=2., step=400,
        applied_joint_torques=[.01, -.02, .03, -.04])
    status = DisturbanceRunStatus(session_id='recording-test', state='running',
        configuration_json='{"frequency_hz":0.1,"cycles":3}')
    # Deliberately distinct truth/estimate channels must survive MCAP unchanged.
    joints = DynamicJointState(joint_names=['robot_1_IOs', 'robot_1__axis_e'], interface_values=[
        InterfaceValue(interface_names=['position.x','position_estimate.x',
            'velocity.x','velocity_estimate.x','roll','roll_estimate',
            'estimated_disturbance.force.x'], values=[1.,1.1,2.,2.1,.3,.4,.25]),
        InterfaceValue(interface_names=['position','filtered_position','velocity','filtered_velocity'],
                       values=[.5,.6,.7,.8])])
    task_wrench = WrenchStamped()
    task_wrench.header.frame_id = 'robot_1_joint_4'
    task_wrench.wrench.force.x = 1.
    samples = {base+'task_estimate':TaskWrenchEstimate(valid=True, rank=6),
               base+'task_wrench':task_wrench, base+'command':command, base+'vehicle/state':vehicle,
               base+'arm/state':arm, base+'status':status, 'dynamic_joint_states':joints}
    from std_msgs.msg import String
    samples['/robot_1_/controller/context'] = String(data='{"revision":1,"selected_controller":"PID"}')
    samples['/robot_1_/performance/kinematics'] = String(data='{"context":{"revision":1}}')
    from tf2_msgs.msg import TFMessage
    from geometry_msgs.msg import TransformStamped
    from simlab.bag_recorder import transient_local_qos
    for index, topic in enumerate(['/tf','/tf_static','/simulation_truth/tf','/simulation_truth/tf_static']):
        transform = TransformStamped(child_frame_id='frame_'+str(index))
        transform.header.frame_id = 'world'
        transform.transform.rotation.w = 1.
        transform.transform.translation.x = float(index)
        samples[topic] = TFMessage(transforms=[transform])
    pubs = {topic:publisher.create_publisher(type(msg), topic,
                transient_local_qos(100) if topic.endswith('tf_static') or topic.endswith('/controller/context') else 10)
            for topic,msg in samples.items()}
    try:
        # Context exists before recording; late subscription must retain it.
        context_topic='/robot_1_/controller/context'
        pubs[context_topic].publish(samples[context_topic])
        assert recorder.start_recording('roundtrip')[0]
        deadline = time.monotonic()+5.
        while time.monotonic()<deadline and not all(p.get_subscription_count() for p in pubs.values()):
            executor.spin_once(timeout_sec=.02)
        assert all(p.get_subscription_count() for p in pubs.values())
        for topic,msg in samples.items():
            if topic != context_topic:
                pubs[topic].publish(msg)
        deadline = time.monotonic()+.5
        while time.monotonic()<deadline:
            executor.spin_once(timeout_sec=.02)
        assert recorder.stop_recording('roundtrip')[0]
        reader = rosbag2_py.SequentialReader()
        reader.open(rosbag2_py.StorageOptions(uri=recorder.bag_dir, storage_id='mcap'),
                    rosbag2_py.ConverterOptions('', ''))
        restored = {}
        while reader.has_next():
            topic,data,_ = reader.read_next()
            if topic in samples:
                restored[topic] = deserialize_message(data, type(samples[topic]))
        assert restored == samples
    finally:
        recorder.stop_recording('roundtrip')
        executor.shutdown()
        recorder.destroy_node()
        publisher.destroy_node()
        rclpy.shutdown()


def test_evaluation_trace_is_opt_in_and_per_robot(monkeypatch):
    monkeypatch.delenv('UVMS_EKF_EVALUATION_TRACE', raising=False)
    assert BagRecorder._evaluation_trace_topic_specs(['robot_1_']) == []
    monkeypatch.setenv('UVMS_EKF_EVALUATION_TRACE', '1')
    specs = BagRecorder._evaluation_trace_topic_specs(['robot_1_', 'robot_2_'])
    assert [s.name for s in specs] == ['/robot_1_ekf_evaluation_trace', '/robot_2_ekf_evaluation_trace']
    assert all(s.type_str == 'std_msgs/msg/Float64MultiArray' and s.qos_depth == 2048 for s in specs)


def test_standard_recording_keeps_both_transform_trees():
    specs = {s.name: s for s in BagRecorder._transform_topic_specs()}
    assert set(specs) == {'/tf', '/tf_static', '/simulation_truth/tf', '/simulation_truth/tf_static'}
    for topic in ['/tf_static', '/simulation_truth/tf_static']:
        assert specs[topic].qos_depth.durability == QoSDurabilityPolicy.TRANSIENT_LOCAL


def test_recorder_publishes_authoritative_state_to_late_clients(tmp_path, monkeypatch):
    import json
    import time
    import rclpy
    from rclpy.node import Node
    from rclpy.executors import SingleThreadedExecutor
    from std_msgs.msg import String
    from simlab.bag_recorder import transient_local_qos
    monkeypatch.setenv('ROS_DOMAIN_ID', '122')
    rclpy.init()
    recorder = BagRecorder([], bag_base_dir=str(tmp_path))
    observer = Node('recorder_state_observer')
    executor = SingleThreadedExecutor()
    executor.add_node(recorder); executor.add_node(observer)
    states = []
    try:
        response = session_request(recorder, 'start', 'status-first')
        assert response.success
        first_directory = recorder.bag_dir
        observer.create_subscription(String, '/bag_recorder_node/status',
            lambda msg: states.append(json.loads(msg.data)), transient_local_qos())
        def receive(recording):
            deadline = time.monotonic()+3.
            while time.monotonic()<deadline and (not states or states[-1]['recording'] is not recording):
                executor.spin_once(timeout_sec=.02)
            assert states and states[-1]['recording'] is recording
        receive(True)
        assert states[-1]['bag_dir'] == first_directory
        assert session_request(recorder, 'stop', 'status-first').success
        receive(False)
        assert session_request(recorder, 'stop', 'status-first').success
        assert session_request(recorder, 'start', 'status-second').success
        assert recorder.bag_dir != first_directory
        receive(True)
        recorder.stop_recording('status-second')
    finally:
        recorder.stop_recording('status-second')
        executor.shutdown(); recorder.destroy_node(); observer.destroy_node()
        rclpy.shutdown()


def test_session_data_and_video_share_the_requested_folder(owned_recorder, tmp_path):
    directory = tmp_path/'one-session'
    response = session_request(owned_recorder, 'start', 'folder-owner', session_directory=str(directory))
    assert response.success and response.bag_dir == str(directory/'mcap')
    assert session_request(owned_recorder, 'stop', 'folder-owner').success
    assert not session_request(owned_recorder, 'start', 'bad-folder', session_directory='relative').success


def test_sync_batches_are_owned_deduplicated_and_finalized_in_mcap(owned_recorder, tmp_path):
    import json
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from std_msgs.msg import String
    recorder = owned_recorder
    assert session_request(recorder, 'start', 'records-owner').success
    first = dict(batch_id='frames', records=[dict(event='video_frames', frames=[dict(frame=0, pts=123)])])
    assert not session_request(recorder, 'append', 'foreign', record_json=json.dumps(first)).success
    assert session_request(recorder, 'append', 'records-owner', record_json=json.dumps(first)).success
    assert session_request(recorder, 'append', 'records-owner', record_json=json.dumps(first)).success
    final = dict(batch_id='final', prior_batches=[first], records=[dict(event='session_metadata', status='completed')])
    assert session_request(recorder, 'stop', 'records-owner', record_json=json.dumps(final)).success
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=recorder.bag_dir, storage_id='mcap'),
                rosbag2_py.ConverterOptions('cdr', 'cdr'))
    records=[]
    while reader.has_next():
        topic, payload, stamp = reader.read_next()
        if topic == '/recording/video_sync':
            records.extend(json.loads(deserialize_message(payload, String).data)['records'])
    assert [record['event'] for record in records] == ['video_frames','session_metadata']
    assert '/recording/video_sync' not in [sub.topic_name for sub in recorder._subs]


def test_final_stop_never_acknowledges_unstored_data_after_closure(owned_recorder):
    import json
    recorder=owned_recorder
    assert session_request(recorder,'start','closed').success
    assert session_request(recorder,'stop','closed').success
    payload=json.dumps(dict(batch_id='never-stored',records=[dict(event='session_metadata')]))
    late=session_request(recorder,'stop','closed',record_json=payload)
    assert not late.success and not late.recording
    assert 'not stored' in late.message
    assert not session_request(recorder,'start','closed').success


def test_lost_stop_reply_can_retry_known_stored_final_batch(owned_recorder):
    import json
    recorder=owned_recorder
    assert session_request(recorder,'start','retry').success
    payload=json.dumps(dict(batch_id='already-stored',records=[dict(event='session_metadata')]))
    assert session_request(recorder,'stop','retry',record_json=payload).success
    assert session_request(recorder,'stop','retry',record_json=payload).success


def test_batch_identity_cannot_acknowledge_different_data(owned_recorder):
    import json
    recorder=owned_recorder
    assert session_request(recorder,'start','identity').success
    first=dict(batch_id='same-key',records=[dict(event='frame',frame=0)])
    assert session_request(recorder,'append','identity',record_json=json.dumps(first)).success
    changed=dict(batch_id='same-key',records=[dict(event='frame',frame=1)])
    assert not session_request(recorder,'append','identity',record_json=json.dumps(changed)).success
    assert session_request(recorder,'stop','identity',record_json=json.dumps(first)).success
    assert not session_request(recorder,'stop','identity',record_json=json.dumps(changed)).success


def test_default_mcap_uses_lossless_native_zstd_chunks(owned_recorder):
    from pathlib import Path
    from mcap.reader import make_reader
    from rclpy.serialization import serialize_message
    from std_msgs.msg import String
    recorder = owned_recorder
    assert session_request(recorder, 'start', 'compressed-native').success
    message = String(data='physical telemetry, identical serialized payload\n' * 2048)
    raw = serialize_message(message)
    write = recorder._make_write_cb('/robot_description')
    for _ in range(32):
        write(message)
    assert session_request(recorder, 'stop', 'compressed-native').success
    file = next(Path(recorder.bag_dir).glob('*.mcap'))
    with file.open('rb') as stream:
        reader = make_reader(stream, validate_crcs=True)
        assert {chunk.compression for chunk in reader.get_summary().chunk_indexes} == {'zstd'}
        messages = [msg.data for _, channel, msg in reader.iter_messages()
                    if channel.topic == '/robot_description']
    assert messages == [raw] * 32
    assert file.stat().st_size < len(raw) * 32 / 2


def test_admission_checks_actual_recording_volume_reserve(owned_recorder, monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr('simlab.bag_recorder.shutil.disk_usage',
                        lambda path: SimpleNamespace(free=1))
    response = session_request(owned_recorder, 'start', 'no-storage')
    assert not response.success and 'free space' in response.message
    assert owned_recorder.writer is None and not owned_recorder._recording


def test_low_space_heartbeat_finalizes_and_reports_failure(owned_recorder, monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace
    recorder = owned_recorder
    assert session_request(recorder, 'start', 'reserve-stop').success
    monkeypatch.setattr('simlab.bag_recorder.shutil.disk_usage',
                        lambda path: SimpleNamespace(free=1))
    recorder._storage_heartbeat()
    assert not recorder._recording and recorder.writer is None
    assert 'finalization reserve' in recorder._status()['error']
    assert (Path(recorder.bag_dir) / 'metadata.yaml').stat().st_size > 0


def test_empty_metadata_does_not_acknowledge_finalization(owned_recorder):
    from pathlib import Path
    from unittest.mock import Mock
    recorder = owned_recorder
    assert session_request(recorder, 'start', 'metadata-owner').success
    real_writer = recorder.writer
    metadata = Path(recorder.bag_dir) / 'metadata.yaml'
    saved = []
    writer = Mock()
    def close():
        if not saved:
            real_writer.close()
            saved.append(metadata.read_bytes())
            metadata.write_bytes(b'')
        else:
            metadata.write_bytes(saved[0])
    writer.close.side_effect = close
    recorder.writer = writer
    first = session_request(recorder, 'stop', 'metadata-owner')
    assert not first.success and 'metadata is missing or empty' in first.message
    assert recorder.writer is writer
    assert session_request(recorder, 'stop', 'metadata-owner').success
