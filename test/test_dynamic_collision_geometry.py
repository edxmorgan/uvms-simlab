from types import SimpleNamespace

import pytest

from ros2_control_blue_reach_5.msg import DynamicObstacle, DynamicObstacleArray
from simlab.dynamic_world import DynamicWorldModel


class Node:
    def get_clock(self):
        return SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=0))

    def create_subscription(self, *args):
        return object()

    def get_logger(self):
        return SimpleNamespace(error=lambda message: None)


def model():
    return DynamicWorldModel(Node(), world_frame='world', robot_radius_provider=lambda: 0.5)


def obstacle(kind=1, dimensions=(1.0,), x=4.0, name='moving'):
    msg = DynamicObstacle()
    msg.id = name
    msg.source = 'scripted'
    msg.collision_type = kind
    msg.collision_dimensions = list(dimensions)
    msg.pose.position.x = x
    msg.pose.orientation.w = 1.0
    return msg



def test_missing_robot_and_stale_snapshot_do_not_look_like_free_space(monkeypatch):
    import simlab.dynamic_world as module
    clock = [10.]
    monkeypatch.setattr(module.time, 'monotonic', lambda:clock[0])
    dynamic = model()
    msg = DynamicObstacleArray()
    msg.header.frame_id = 'world'
    msg.unavailable_robot_owners = ['robot_1_']
    dynamic.update_from_msg(msg)
    assert dynamic.min_clearance_xyz([0,0,0], exclude_owner='robot_2_').distance_m == -float('inf')
    assert dynamic.min_clearance_xyz([0,0,0], exclude_owner='robot_1_') is None
    clock[0] += 2.
    assert dynamic.min_clearance_xyz([0,0,0], exclude_owner='robot_1_').distance_m == -float('inf')


def test_prediction_accounts_for_sample_age_and_requires_robot_velocity(monkeypatch):
    import simlab.dynamic_world as module
    monkeypatch.setattr(module.time, 'monotonic', lambda:10.)
    dynamic = model()
    obj = obstacle(x=2., dimensions=(.2,), name='robot/other')
    obj.source='robot'; obj.owner_robot='robot_2_'; obj.velocity_valid=True
    obj.twist.linear.x = -1.
    obj.stamp.sec = 3
    msg = DynamicObstacleArray(obstacles=[obj])
    msg.header.frame_id='world'; msg.header.stamp.sec=3; msg.header.stamp.nanosec=200000000
    dynamic.update_from_msg(msg)
    assert dynamic.min_clearance_xyz([0,0,0], exclude_owner='robot_1_', t_offset=.3).distance_m == pytest.approx(.8)
    obj.velocity_valid=False
    msg.obstacles=[obj]; dynamic.update_from_msg(msg)
    assert dynamic.min_clearance_xyz([0,0,0], exclude_owner='robot_1_', t_offset=.3).distance_m == -float('inf')
