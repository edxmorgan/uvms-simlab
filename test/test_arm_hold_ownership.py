from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
from geometry_msgs.msg import Pose
from simlab.robot import Robot
from simlab.uvms_backend import UVMSBackendCore

def fixture():
    robot = SimpleNamespace(arm=SimpleNamespace(), k_robot=0, prefix='robot_1_',
        sim_reset_hold=False, task_based_controller=False, _arm_target_initialized=True,
        manipulator_inverse_kinematics=Mock(return_value=[3.14,.41,.18,0.]),
        get_state=lambda: {'pose':[0.]*6, 'q':[3.1,.7,.4,2.1]},
        enable_planner_output=Mock())
    backend = UVMSBackendCore.__new__(UVMSBackendCore)
    backend.robot_selected = robot
    backend._robot_targets = {}
    backend.arm_base_wrt_vehicle_center_Pose = Pose()
    backend._validate_arm_base_target = Mock()
    return robot,backend

def test_hold_survives_timer_until_explicit_valid_target():
    robot,backend=fixture()
    Robot.hold_pose_with_feedback(robot)
    for _ in range(20):
        UVMSBackendCore.initialize_arm_target_from_feedback(backend)
    np.testing.assert_array_equal(robot.arm.q_command,[3.1,.7,.4,2.1])
    robot.manipulator_inverse_kinematics.assert_not_called()
    backend._validate_arm_base_target.side_effect=ValueError('body overlap')
    assert not UVMSBackendCore.set_task_target_arm_base(backend,robot,Pose())[0]
    assert robot._arm_feedback_hold
    backend._validate_arm_base_target.side_effect=None
    assert UVMSBackendCore.set_task_target_arm_base(backend,robot,Pose())[0]
    UVMSBackendCore.initialize_arm_target_from_feedback(backend)
    np.testing.assert_array_equal(robot.arm.q_command,[3.14,.41,.18,0.])



def test_starting_vehicle_plan_does_not_replace_new_arm_goal():
    robot,backend=fixture()
    robot.node=Mock();robot.planner_name='Bitstar'
    robot._replay_is_active=lambda:False
    robot._pose_from_state_in_frame=lambda frame:Pose()
    robot.world_frame='world';robot.abrupt_planner_stop=Mock()
    robot.hold_current_state_with_feedback=lambda **kw:Robot.hold_pose_with_feedback(robot,**kw)
    robot._pose_to_xyz_quat_wxyz=lambda pose:([0.,0.,0.],[1.,0.,0.,0.])
    robot._get_vehicle_goal_from_marker=lambda pose:([1.,0.,0.],[1.,0.,0.,0.])
    robot._log_plan_context=Mock();robot._save_vehicle_goal_from_target=Mock()
    robot.planner_action_client=Mock();robot.planner_action_client.send_goal.return_value=True
    robot._send_vehicle_plan_from_current_state=lambda *args:Robot._send_vehicle_plan_from_current_state(robot,*args)
    robot.arm.q_command=[2.,1.,1.2,3.];robot.arm.dq_command=[0.]*4;robot.arm.ddq_command=[0.]*4
    robot._arm_feedback_hold=False
    assert Robot.plan_vehicle_trajectory_action(robot,Pose())
    assert robot.arm.q_command==[2.,1.,1.2,3.]
    assert not robot._arm_feedback_hold
