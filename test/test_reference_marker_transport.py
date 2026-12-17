"""Reference snapshots are complete latest state, separate from durable paths."""
import time
import uuid
from unittest.mock import Mock

import numpy as np
import pytest
from builtin_interfaces.msg import Time
from scipy.spatial.transform import Rotation
from visualization_msgs.msg import Marker, MarkerArray
from rclpy.qos import HistoryPolicy, ReliabilityPolicy, DurabilityPolicy

from simlab.planner_markers import ReferenceMarkerPublisher


def sample(x=1., *, frame='world', stamp=None, velocity=(-.1, .02, -.03)):
    return dict(frame_id=frame, xyz=[x, 2., -3.], velocity=velocity,
                sample_stamp=stamp or Time(sec=10))


def test_reference_transport_is_per_robot_latest_only_and_legacy_cleanup_is_owned():
    node, legacy = Mock(), Mock()
    node.get_clock().now().to_msg.return_value = Time(sec=1)
    stream = ReferenceMarkerPublisher(node, 'robot_2_', base_id=7,
        legacy_publisher=legacy, world_frame='ocean')
    message_type, topic, qos = node.create_publisher.call_args.args
    assert message_type is MarkerArray and topic == '/robot_2_/reference/markers'
    assert qos.history == HistoryPolicy.KEEP_LAST and qos.depth == 1
    assert qos.reliability == ReliabilityPolicy.BEST_EFFORT
    assert qos.durability == DurabilityPolicy.VOLATILE
    deletes = [call.args[0] for call in legacy.publish.call_args_list]
    assert {(m.ns, m.id, m.action, m.header.frame_id) for m in deletes} == {
        ('planner/robot_2_', 107, Marker.DELETE, 'ocean'),
        ('planner/robot_2_/tool', 107, Marker.DELETE, 'ocean')}
    stream.publish(Time(sec=2), vehicle=sample())
    stream.clear(Time(sec=3))
    assert legacy.publish.call_count == 2


def test_snapshot_carries_both_layers_frames_stamps_direction_and_expiration():
    stream = ReferenceMarkerPublisher(Mock(), 'robot_1_')
    stamp = Time(sec=10, nanosec=123)
    stream.publish(Time(sec=11), vehicle=sample(stamp=stamp),
                   tool=sample(2., frame='robot_1_map', stamp=stamp))
    message = stream.pub.publish.call_args.args[0]
    assert len(message.markers) == 2
    for index, marker in enumerate(message.markers):
        assert marker.ns == 'planner/robot_1_' + ('/tool' if index else '')
        assert marker.header.frame_id == ('robot_1_map' if index else 'world')
        assert marker.header.stamp == stamp
        assert marker.action == Marker.ADD and marker.type == Marker.ARROW
        assert marker.pose.position.x == index + 1.
        assert marker.lifetime.sec + marker.lifetime.nanosec/1e9 == .5
        q = marker.pose.orientation
        direction = Rotation.from_quat([q.x, q.y, q.z, q.w]).apply([1., 0., 0.])
        expected = np.array([-.1, .02, -.03])
        np.testing.assert_allclose(direction, expected/np.linalg.norm(expected))
    # Stationary ADDs must refresh before their lifetime, including after reconnect.
    stream.publish(Time(sec=12), vehicle=sample(velocity=(0., 0., 0.)))
    first = stream.pub.publish.call_args.args[0].markers[0]
    assert first.type == Marker.SPHERE
    stream.publish(Time(sec=12, nanosec=10_000_000), vehicle=sample(velocity=(0., 0., 0.)))
    assert stream.pub.publish.call_count == 3


def test_joint_snapshot_deletes_tool_and_idle_clear_deletes_both_once():
    stream = ReferenceMarkerPublisher(Mock(), 'robot_1_')
    stream.publish(Time(sec=1), vehicle=sample(), tool=sample())
    stream.publish(Time(sec=2), vehicle=sample())
    assert [m.action for m in stream.pub.publish.call_args.args[0].markers] == [Marker.ADD, Marker.DELETE]
    stream.clear(Time(sec=3))
    cleared = stream.pub.publish.call_args.args[0]
    assert len(cleared.markers) == 2 and all(m.action == Marker.DELETE for m in cleared.markers)
    stream.clear(Time(sec=4))
    assert stream.pub.publish.call_count == 3
    # A new plan restores a full snapshot after clearing.
    stream.publish(Time(sec=5), vehicle=sample(), tool=sample())
    assert all(m.action == Marker.ADD for m in stream.pub.publish.call_args.args[0].markers)


def test_snapshot_rejects_mixed_sample_times_before_publishing_any_slot():
    stream = ReferenceMarkerPublisher(Mock(), 'robot_1_')
    with pytest.raises(ValueError, match='one sample timestamp'):
        stream.publish(Time(sec=11), vehicle=sample(stamp=Time(sec=10)),
                       tool=sample(stamp=Time(sec=11)))
    stream.pub.publish.assert_not_called()
    stream.publish(Time(sec=11), vehicle=sample(stamp=Time(sec=10)))
    assert all(marker.header.stamp == Time(sec=10)
               for marker in stream.pub.publish.call_args.args[0].markers)


def test_slow_ros_consumer_gets_latest_complete_independent_robot_snapshots():
    import rclpy
    from rclpy.context import Context
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import QoSProfile
    context = Context()
    rclpy.init(context=context, domain_id=168)
    node = rclpy.create_node('reference_transport_' + uuid.uuid4().hex, context=context)
    executor = SingleThreadedExecutor(context=context)
    executor.add_node(node)
    try:
        suffix = uuid.uuid4().hex
        streams = [ReferenceMarkerPublisher(node, 'test_' + suffix + name) for name in ('a', 'b')]
        received = [[], []]
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                         durability=DurabilityPolicy.VOLATILE)
        subscriptions = [node.create_subscription(MarkerArray, stream.topic, received[i].append, qos)
                         for i, stream in enumerate(streams)]
        deadline = time.monotonic()+3.
        while any(stream.pub.get_subscription_count() == 0 for stream in streams) and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=.01)
        assert all(stream.pub.get_subscription_count() == 1 for stream in streams)
        # Fill the middleware without consuming. Old individual-Marker FIFO
        # transport would replay hundreds of old samples from this burst.
        for i in range(200):
            streams[0].publish(Time(sec=1), vehicle=sample(float(i)), tool=sample(float(i)+.5))
        streams[1].publish(Time(sec=1), vehicle=sample(777.), tool=sample(777.5))
        for _ in range(3):
            streams[0].publish(Time(sec=2), vehicle=sample(999.), tool=sample(999.5))
            time.sleep(.01)
        deadline = time.monotonic()+2.
        while any(not rows for rows in received) and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=.02)
        assert all(len(rows) == 1 for rows in received)
        for rows, expected in zip(received, (999., 777.)):
            markers = rows[0].markers
            assert len(markers) == 2 and all(m.action == Marker.ADD for m in markers)
            assert [m.pose.position.x for m in markers] == [expected, expected+.5]
        # A reconnect never replays the previous plan's stationary reference.
        late = []
        subscriptions.append(node.create_subscription(MarkerArray, streams[0].topic, late.append, qos))
        deadline = time.monotonic()+2.
        while streams[0].pub.get_subscription_count() < 2 and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=.01)
        until = time.monotonic()+.05
        while time.monotonic() < until:
            executor.spin_once(timeout_sec=.005)
        assert not late
        streams[0].publish(Time(sec=3), vehicle=sample(1000., velocity=(0., 0., 0.)))
        deadline = time.monotonic()+2.
        while not late and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=.01)
        assert len(late) == 1
        assert late[0].markers[0].pose.position.x == 1000.
        assert late[0].markers[0].type == Marker.SPHERE
        assert late[0].markers[1].action == Marker.DELETE
        assert subscriptions  # Keep subscriptions alive throughout the test.
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown(context=context)
