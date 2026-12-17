import time
from types import SimpleNamespace as NS
from unittest.mock import Mock
import numpy as np
import pytest
from simlab.robot import Robot,ControlMode,ControllerSpec
from simlab.controllers.cmd_replay import CmdReplayController,CmdReplayState


@pytest.mark.parametrize('repeats',[1,2])
def test_end_of_pass_never_calls_feedback_with_missing_reference(repeats):
    node=Mock();params={'cmd_replay_profile':'','cmd_replay_enabled':False,'cmd_replay_max_sim_time_step_sec':1.}
    node.get_parameter.side_effect=lambda key:NS(value=params[key])
    replay=CmdReplayController(node,robot_prefix='robot_1_')
    replay.enabled=True;replay.lifecycle_state=CmdReplayState.PLAYING
    replay.repeats=repeats;replay.times_sec=np.array([0.,.5]);replay.duration_sec=1.
    replay._sample_time_sec=1.;replay.set_sim_time=Mock()
    replay.subsystem_mode.update(vehicle='track_reference',manipulator='track_reference',feedback_controller='PID')
    robot=Robot.__new__(Robot);robot.node=node;robot.prefix='robot_1_'
    robot.control_mode=ControlMode.REPLAY;robot.sim_reset_hold=False
    robot.get_state=lambda:dict(status='active',sim_time=2.,pose=[0.]*6,body_vel=[0.]*6,
        q=[0.]*4,dq=[0.]*4,grasper_q=[0.],grasper_qdot=[0.],dt=.01)
    robot.active_controller_instance=lambda:replay
    fail=Mock(side_effect=AssertionError('feedback invoked after the final sample'))
    robot._controllers={'PID':ControllerSpec('PID',vehicle_fn=fail,arm_fn=fail)}
    robot._stop_replay_session_recording=Mock();robot.publish_commands=Mock()
    robot.reset_simulation_with_state=Mock()
    robot._control_tick=time.monotonic()-.01
    robot.control_loop_callback()
    fail.assert_not_called()
    robot.publish_commands.assert_called_once_with([0.]*6,[0.]*5)
    assert robot._replay_tracking_reference is None
    if repeats==1:
        robot._stop_replay_session_recording.assert_called_once_with('complete')
        robot.reset_simulation_with_state.assert_not_called()
    else:
        robot._stop_replay_session_recording.assert_called_once_with('pass_complete')
        robot.reset_simulation_with_state.assert_called_once()
