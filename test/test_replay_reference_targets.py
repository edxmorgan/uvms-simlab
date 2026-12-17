import time
from types import SimpleNamespace
from unittest.mock import Mock





def test_reset_waits_for_state_published_after_service_completion(monkeypatch):
    from simlab.robot import Robot
    from ros2_control_blue_reach_5.srv import ResetSimUvms
    from control_msgs.msg import DynamicJointState
    callbacks={};success=Mock();failure=Mock()
    robot=SimpleNamespace(sim_reset_hold=True,_reset_local_command_state=Mock(),prefix='robot_1_',
        node=Mock(),update_state=Mock(),_call_reset_state_service=lambda **kw:callbacks.update(kw))
    robot.node.get_clock.return_value.now.return_value.nanoseconds=100
    Robot.reset_simulation_with_state(robot,ResetSimUvms.Request(),success,failure)
    msg=DynamicJointState();msg.header.stamp.nanosec=99
    Robot.listener_callback(robot,msg)
    success.assert_not_called()
    callbacks['on_success']()
    Robot.listener_callback(robot,msg)
    success.assert_not_called()
    msg.header.stamp.nanosec=100
    Robot.listener_callback(robot,msg)
    success.assert_not_called()
    msg.header.stamp.nanosec=101
    Robot.listener_callback(robot,msg)
    success.assert_called_once();failure.assert_not_called()
    assert robot._state_feedback_pending is None
    Robot.listener_callback(robot,msg)
    success.assert_called_once()


def test_reset_feedback_timeout_holds_commands():
    from simlab.robot import Robot
    failure=Mock()
    robot=SimpleNamespace(_state_feedback_pending={'deadline':0.,'failure':failure},
        publish_commands=Mock(),node=Mock(),sim_reset_hold=False,get_state=Mock())
    robot._control_tick = time.monotonic() - .01
    Robot.control_loop_callback(robot)
    robot.publish_commands.assert_called_once_with([0.]*6,[0.]*5)
    robot.get_state.assert_not_called();failure.assert_called_once()
    assert robot.sim_reset_hold and robot._state_feedback_pending is None
