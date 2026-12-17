"""Actual DDS backlog behavior while the coherent executor is briefly busy."""
import time
import uuid
import pytest
import rclpy
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import QoSProfile, QoSHistoryPolicy, QoSReliabilityPolicy, QoSDurabilityPolicy
from control_msgs.msg import DynamicJointState
from simlab.robot import control_state_qos


@pytest.mark.parametrize('latest', [False, True])
def test_busy_executor_consumes_latest_state_instead_of_old_queue(latest):
    context=Context()
    # Isolated domain: never publish a diagnostic on the hardware domain.
    rclpy.init(context=context,domain_id=179)
    publisher=rclpy.create_node('feedback_publisher_'+uuid.uuid4().hex[:8],context=context)
    consumer=rclpy.create_node('feedback_consumer_'+uuid.uuid4().hex[:8],context=context)
    executor=SingleThreadedExecutor(context=context);executor.add_node(consumer)
    try:
        topic='/feedback_transport_test_'+uuid.uuid4().hex
        qos=control_state_qos() if latest else QoSProfile(depth=10)
        assert qos.history==QoSHistoryPolicy.KEEP_LAST
        assert qos.reliability==QoSReliabilityPolicy.RELIABLE
        assert qos.durability==QoSDurabilityPolicy.VOLATILE
        received=[]
        consumer.create_subscription(DynamicJointState,topic,
            lambda msg:received.append(msg.header.stamp.nanosec),qos)
        pub=publisher.create_publisher(DynamicJointState,topic,10)
        deadline=time.monotonic()+3
        while pub.get_subscription_count()==0 and time.monotonic()<deadline:time.sleep(.01)
        assert pub.get_subscription_count()==1
        # DDS receives frames while the executor cannot take callbacks, as it
        # does during a control solve or another serialized callback.
        for sequence in range(1,21):
            msg=DynamicJointState();msg.header.stamp.nanosec=sequence
            pub.publish(msg);time.sleep(.002)
        time.sleep(.1)
        deadline=time.monotonic()+.4
        while time.monotonic()<deadline:executor.spin_once(timeout_sec=.01)
        assert received and received[-1]==20
        if latest:assert received==[20],received
        else:assert len(received)>1 and received[0]<20,received
    finally:
        executor.shutdown();consumer.destroy_node();publisher.destroy_node();context.shutdown()
