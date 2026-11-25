from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
import pytest
from geometry_msgs.msg import Pose
from visualization_msgs.msg import InteractiveMarkerFeedback
from simlab.robot import Robot
from simlab.uvms_backend import UVMSBackendCore
from simlab.interactive_control import InteractiveControlsNode

def fixture():
    robot = SimpleNamespace(arm=SimpleNamespace(), k_robot=0, prefix='robot_1_',
        sim_reset_hold=False, task_based_controller=False, _arm_target_initialized=True,
        manipulator_inverse_kinematics=Mock(return_value=[3.14,.41,.18,0.]),
        get_state=lambda: {'pose':[0.]*6, 'q':[3.1,.7,.4,2.1]},
        enable_planner_output=Mock())
    backend = SimpleNamespace(robot_selected=robot, target_arm_base_endeffector_pose=Pose(),
        set_robot_selected=Mock(), is_valid_arm_base_task=Mock(return_value=True))
    return robot,backend

def test_hold_survives_timer_until_explicit_valid_target():
    robot,backend=fixture()
    Robot.hold_pose_with_feedback(robot)
    for _ in range(20):
        UVMSBackendCore.initialize_arm_target_from_feedback(backend)
    np.testing.assert_array_equal(robot.arm.q_command,[3.1,.7,.4,2.1])
    robot.manipulator_inverse_kinematics.assert_not_called()
    backend.is_valid_arm_base_task.return_value=False
    assert not UVMSBackendCore.set_task_target_arm_base(backend,robot,Pose())[0]
    assert robot._arm_feedback_hold
    backend.is_valid_arm_base_task.return_value=True
    assert UVMSBackendCore.set_task_target_arm_base(backend,robot,Pose())[0]
    UVMSBackendCore.initialize_arm_target_from_feedback(backend)
    np.testing.assert_array_equal(robot.arm.q_command,[3.14,.41,.18,0.])

@pytest.mark.parametrize('event',[InteractiveMarkerFeedback.KEEP_ALIVE,
    InteractiveMarkerFeedback.MOUSE_DOWN,InteractiveMarkerFeedback.MOUSE_UP,
    InteractiveMarkerFeedback.BUTTON_CLICK,InteractiveMarkerFeedback.MENU_SELECT])
def test_non_motion_feedback_does_not_release_hold(event):
    ui=SimpleNamespace(uvms_backend=SimpleNamespace(set_task_target_arm_base=Mock()))
    InteractiveControlsNode.arm_base_task_marker_processFeedback(ui,
        InteractiveMarkerFeedback(event_type=event))
    ui.uvms_backend.set_task_target_arm_base.assert_not_called()

def test_pose_feedback_still_submits_explicit_target():
    backend=SimpleNamespace(robot_selected=object(),target_arm_base_endeffector_pose=Pose(),
        arm_base_target_frame='arm_base',set_task_target_arm_base=Mock(return_value=(True,'accepted')))
    ui=SimpleNamespace(uvms_backend=backend,sync_endeffector_world_marker_pose=Mock(),
        get_logger=Mock(return_value=Mock()))
    event=InteractiveMarkerFeedback(event_type=InteractiveMarkerFeedback.POSE_UPDATE)
    InteractiveControlsNode.arm_base_task_marker_processFeedback(ui,event)
    backend.set_task_target_arm_base.assert_called_once_with(backend.robot_selected,event.pose)
    ui.sync_endeffector_world_marker_pose.assert_called_once()


def test_vehicle_only_hold_preserves_explicit_arm_goal_and_ownership():
    robot,backend=fixture()
    robot.arm.q_command=[2.,1.,1.2,3.]
    robot.arm.dq_command=[.1]*4;robot.arm.ddq_command=[.2]*4
    robot._arm_feedback_hold=False
    Robot.hold_pose_with_feedback(robot,hold_arm=False)
    assert robot.arm.q_command==[2.,1.,1.2,3.]
    assert robot.arm.dq_command==[.1]*4 and robot.arm.ddq_command==[.2]*4
    assert not robot._arm_feedback_hold
    UVMSBackendCore.initialize_arm_target_from_feedback(backend)
    robot.manipulator_inverse_kinematics.assert_not_called()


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


def startup_backend():
    import casadi as ca
    from pathlib import Path
    from simlab.robot import ControlMode
    backend = UVMSBackendCore.__new__(UVMSBackendCore)
    backend.node = Mock()
    backend.on_targets_reset = Mock()
    backend._set_camera_frame_for_robot = Mock()
    backend._robot_targets = {}
    backend.robot_selected = None
    root = Path(__file__).parents[1]/'resource'
    fk = ca.Function.load(str(root/'model_functions/arm/fk_eval.casadi'))
    backend.robots = []
    for index, q in enumerate(([2.4, .97, .55, 2.], [3.1, .7, .4, 2.1])):
        state = {'q': list(q)}
        robot = SimpleNamespace(k_robot=index, prefix=f'robot_{index+1}_',
            _arm_target_initialized=False, task_based_controller=False,
            control_mode=ControlMode.PLANNER, execution_gate=SimpleNamespace(ready=Mock(return_value=False)),
            arm=SimpleNamespace(q_command=[0.]*4), get_state=lambda state=state: state,
            fk_eval=Mock(wraps=fk), manipulator_inverse_kinematics=Mock(return_value=list(q)))
        backend.robots.append(robot)
    backend.initialise_target_Poses()
    backend.set_robot_selected(0)
    return backend


def test_startup_waits_for_feedback_then_seeds_exact_fk_without_ik():
    from simlab.controller_profiles import select_controller_defaults
    arm, _ = select_controller_defaults()
    backend = startup_backend(); robot = backend.robot_selected
    backend.initialize_arm_target_from_feedback()
    robot.fk_eval.assert_not_called()
    assert not robot._arm_target_initialized
    robot.execution_gate.ready.return_value = True
    for _ in range(100):
        backend.initialize_arm_target_from_feedback()
    robot.fk_eval.assert_called_once()
    robot.manipulator_inverse_kinematics.assert_not_called()
    q = robot.get_state()['q']
    xyz = np.asarray(robot.fk_eval._mock_wraps(q, np.zeros(6), np.zeros(6), arm.tipOffset)[-1]).ravel()[:3]
    pose = backend.target_arm_base_endeffector_pose
    np.testing.assert_allclose([pose.position.x, pose.position.y, pose.position.z], xyz)
    np.testing.assert_array_equal(robot.arm.q_command, q)
    assert robot._arm_feedback_hold
    backend.on_targets_reset.assert_called_once()


def test_each_robot_initializes_once_and_selection_restores_its_target():
    backend = startup_backend()
    for robot in backend.robots:
        robot.execution_gate.ready.return_value = True
    backend.initialize_arm_target_from_feedback()
    first = backend.target_arm_base_endeffector_pose
    backend.set_robot_selected(1)
    backend.initialize_arm_target_from_feedback()
    assert backend.target_arm_base_endeffector_pose != first
    backend.set_robot_selected(0)
    backend.initialize_arm_target_from_feedback()
    assert backend.target_arm_base_endeffector_pose == first
    for robot in backend.robots:
        robot.fk_eval.assert_called_once()
        robot.manipulator_inverse_kinematics.assert_not_called()


def test_rejected_explicit_target_keeps_marker_and_command_without_timer_retry():
    backend = startup_backend(); robot = backend.robot_selected
    robot.execution_gate.ready.return_value = True
    backend.initialize_arm_target_from_feedback()
    old_pose = backend.target_arm_base_endeffector_pose
    old_joints = robot.arm.q_command.copy()
    backend.is_valid_arm_base_task = Mock(return_value=True)  # coarse hull admits candidate
    robot.manipulator_inverse_kinematics.side_effect = ValueError('position error 0.2147 m')
    requested = Pose(); requested.position.x = .3
    ok, reason = backend.set_task_target_arm_base(robot, requested)
    assert not ok and '0.2147' in reason
    for _ in range(100):
        backend.initialize_arm_target_from_feedback()
    robot.manipulator_inverse_kinematics.assert_called_once()
    assert backend.target_arm_base_endeffector_pose == old_pose
    assert robot.arm.q_command == old_joints
    assert robot._arm_feedback_hold


def test_explicit_target_before_initialization_is_not_overwritten():
    backend = startup_backend(); robot = backend.robot_selected
    backend.is_valid_arm_base_task = Mock(return_value=True)
    robot.execution_gate.ready.return_value = True
    requested = Pose(); requested.position.x = .3
    assert backend.set_task_target_arm_base(robot, requested)[0]
    backend.initialize_arm_target_from_feedback()
    robot.fk_eval.assert_not_called()
    robot.manipulator_inverse_kinematics.assert_called_once()
    assert backend.target_arm_base_endeffector_pose == requested
    assert not robot._arm_feedback_hold


def test_arm_base_target_does_not_replace_task_space_joint_reference():
    backend = startup_backend(); robot = backend.robot_selected
    robot.task_based_controller = True
    robot.arm.q_command = [1., 2., 3., 4.]
    backend.is_valid_arm_base_task = Mock(return_value=True)
    assert backend.set_task_target_arm_base(robot, Pose())[0]
    assert robot.arm.q_command == [1., 2., 3., 4.]
