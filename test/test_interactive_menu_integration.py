"""Exercise menu callbacks without sending commands to ROS or a robot."""
from types import SimpleNamespace as NS
from unittest.mock import Mock
import numpy as np
import pytest
from interactive_markers.menu_handler import MenuHandler as MH
from simlab.interactive_control import InteractiveControlsNode as UI
from simlab.uvms_backend import UVMSBackendCore as Backend
from simlab.robot import ControlSpace, ControlMode


@pytest.fixture
def ui():
    robot=Mock(prefix='robot_1_',k_robot=0,ik_base_align_w=1.,ik_align_vehicle_heading=False,
               ik_tool_axis=np.array([0.,0.,1.]),control_space=ControlSpace.TASK_SPACE,
               controller_name='PID',planner_name='RRT',active_dynamics_profile='default')
    robot.arm=NS(grasp_command=.0137,grasper_open_position=.0137,grasper_closed_position=.0004)
    backend=Mock(robot_selected=robot,robots=[robot])
    backend.recording=NS(active=False,mode=None,state=NS(value='idle'))
    node=NS(uvms_backend=backend,menu_handler=MH(),server=Mock(),get_logger=Mock(return_value=Mock()),
            recording_menu=Mock())
    for name in ('_refresh_robot_menu_state','_set_mcap_recording_menu_state','_refresh_task_planner_menu','_refresh_replay_recording_menu'):
        setattr(node,name,lambda *a,_name=name,**kw:getattr(UI,_name)(node,*a,**kw))
    for name in ('_refresh_vehicle_waypoint_delete_menu','_apply_task_control_mode',
                 '_apply_joint_control_mode','_set_selected_robot_menu_state','configure_selected_robot'):
        setattr(node,name,Mock())
    for field,values in [('axis_menu_map',[np.eye(3)[i] for i in range(3)]+[None]),
                         ('grasp_menu_map',['open','close']),('controller_menu_map',['PID','InvDyn']),
                         ('planner_menu_map',['RRT','Bitstar']),('control_space_menu_map',list(ControlSpace)),
                         ('task_planner_menu_map',['endpoint','WholeBodyRRTConnect']),
                         ('csv_profile_menu_map',['example']),('dynamics_profile_menu_map',['default'])]:
        setattr(node,field,{node.menu_handler.insert(str(i)):v for i,v in enumerate(values)})
    for name in ('replay_recording_handle','start_recording_handle','stop_recording_handle','obstacle_marker_handle','align_vehicle_heading_handle'):
        setattr(node,name,node.menu_handler.insert(name))
    backend.replay_recording_enabled.return_value=False
    backend.task_planner_status.return_value=dict(name='endpoint',ready=True,preparing=False)
    return node


def feedback(handle=0):
    return NS(menu_entry_id=handle,marker_name='arm_base_task_marker')



def test_scene_reset_syncs_marker_poses_and_cloud_frames(ui):
    from geometry_msgs.msg import Pose
    ui.uvms_backend.robot_selected.task_based_controller = False
    vehicle, arm = Pose(), Pose()
    vehicle.position.x = -2.45
    arm.position.z = .31
    ui.uvms_backend.target_vehicle_pose = vehicle
    ui.uvms_backend.target_arm_base_endeffector_pose = arm
    ui.uv_marker = NS(name='uv_marker', pose=Pose())
    ui.arm_base_task_marker = NS(name='arm_base_task_marker', pose=Pose())
    UI._sync_reset_target_markers(ui)
    assert ui.uv_marker.pose == vehicle
    assert ui.arm_base_task_marker.pose == arm
    assert ui.uv_marker.pose is not vehicle
    ui.server.setPose.assert_any_call('uv_marker', vehicle)
    ui.server.setPose.assert_any_call('arm_base_task_marker', arm)
    ui.uvms_backend.target_vehicle_in_world_tf_timer_callback.assert_called_once()
    ui.uvms_backend.target_arm_base_tf_timer_callback.assert_called_once()
    assert ui.server.applyChanges.called



def test_robot_selection_restores_independent_targets_and_task_marker():
    from geometry_msgs.msg import Pose
    from visualization_msgs.msg import InteractiveMarker
    backend = Backend.__new__(Backend)
    backend.node = Mock()
    backend._set_camera_frame_for_robot = Mock()
    backend._robot_targets = {}
    backend.robot_selected = None
    backend.world_frame = 'world'
    backend.arm_base_target_frame = 'arm_target'
    first = NS(k_robot=0, prefix='robot_1_', control_space=ControlSpace.TASK_SPACE)
    second = NS(k_robot=1, prefix='robot_2_', control_space=ControlSpace.JOINT_SPACE)
    backend.robots = [first, second]
    backend.initialise_target_Poses()
    backend.set_robot_selected(0)
    backend.target_vehicle_pose.position.x = 1.
    target=Pose(); target.orientation.w=1.; target.position.x=3.
    backend.target_world_endeffector_pose=target
    backend.target_arm_base_endeffector_pose.position.x = .3
    original = backend.target_world_endeffector_pose
    backend.set_robot_selected(1)
    backend.target_vehicle_pose.position.x = 10.
    target=Pose(); target.orientation.w=1.; target.position.x=13.
    backend.target_world_endeffector_pose=target
    backend.target_arm_base_endeffector_pose.position.x = .7
    backend.set_robot_selected(0)
    assert backend.target_world_endeffector_pose.position.x == 3.
    assert backend.target_vehicle_pose.position.x == 1.
    assert backend.target_arm_base_endeffector_pose.position.x == .3
    assert backend.target_world_endeffector_pose == original
    node = NS(uvms_backend=backend, server=Mock(), menu_handler=Mock(),
        arm_base_task_marker=InteractiveMarker(), _clear_markers=Mock(),
        _configure_arm_marker_mode=Mock(), _ensure_menu_control=Mock(),
        world_task_marker_processFeedback=Mock())
    node.arm_base_task_marker.pose.position.x = 13. # robot 2's previous marker
    UI._apply_task_control_mode(node, first, abort_motion=False)
    assert node.arm_base_task_marker.header.frame_id == 'world'
    assert node.arm_base_task_marker.pose.position.x == 3.
    backend.set_robot_selected(1)
    assert backend.target_world_endeffector_pose.position.x == 13.
    assert backend.target_vehicle_pose.position.x == 10.


def test_task_feedback_uses_world_pose_without_other_robot_transform(ui):
    from visualization_msgs.msg import InteractiveMarkerFeedback
    from geometry_msgs.msg import Pose
    backend = ui.uvms_backend
    backend.scene_transition = False
    backend.world_frame = 'world'
    backend.target_world_endeffector_pose = Pose()
    backend.target_world_endeffector_pose.position.x = 3.
    backend.set_task_target_world.return_value = (True, 'ok')
    msg = InteractiveMarkerFeedback()
    msg.event_type = msg.POSE_UPDATE
    msg.header.frame_id = 'world'
    msg.pose.position.x = 4.
    UI.world_task_marker_processFeedback(ui, msg)
    backend.set_task_target_world.assert_called_once_with(backend.robot_selected, msg.pose, notify_view=False)
    backend.robot_selected.try_transform_pose.assert_not_called()



def test_plan_execute_rejects_failed_controller_activation():
    backend = Backend.__new__(Backend)
    backend.node = Mock()
    backend.plan_task_trajectory = Mock()
    robot = NS(controller_name='PID', control_mode=ControlMode.TELEOP,
        set_controller=Mock(return_value=False), task_based_controller=True)
    assert not backend.plan_execute_robot(robot)
    backend.plan_task_trajectory.assert_not_called()



@pytest.mark.parametrize('kind', ['vehicle', 'world'])
def test_rejected_drag_restores_backend_target(ui, kind):
    from geometry_msgs.msg import Pose
    from visualization_msgs.msg import InteractiveMarkerFeedback
    backend = ui.uvms_backend
    backend.scene_transition = False
    backend.world_frame = 'world'
    accepted = Pose()
    accepted.position.x = 2.
    feedback = InteractiveMarkerFeedback()
    feedback.event_type = feedback.POSE_UPDATE
    feedback.header.frame_id = 'world'
    feedback.marker_name = 'uv_marker' if kind == 'vehicle' else 'arm_base_task_marker'
    feedback.pose.position.x = 8.
    if kind == 'vehicle':
        backend.target_vehicle_pose = accepted
        backend.set_vehicle_target.return_value = (False, 'rejected')
        UI.vehicle_marker_processFeedback(ui, feedback)
    else:
        backend.target_world_endeffector_pose = accepted
        backend.set_task_target_world.return_value = (False, 'rejected')
        UI.world_task_marker_processFeedback(ui, feedback)
    ui.server.setPose.assert_called_once_with(feedback.marker_name, accepted)
    ui.server.applyChanges.assert_not_called()



def test_vehicle_drag_updates_backend_without_echoing_intermediate_marker_poses(ui):
    import copy
    from geometry_msgs.msg import Pose
    from rclpy.clock import Clock
    from simlab.interactive_control import TargetMarkerServer
    from visualization_msgs.msg import InteractiveMarker, InteractiveMarkerFeedback

    node = Mock()
    node.get_clock.return_value = Clock()
    server = TargetMarkerServer(node, 'target_drag_test')
    ui.server = server
    backend = ui.uvms_backend
    backend.target_vehicle_pose = Pose()

    def accept(robot, pose, *, notify_view):
        backend.target_vehicle_pose = copy.deepcopy(pose)
        backend.target_vehicle_pose.position.z = max(-2., pose.position.z)
        return True, 'accepted'

    backend.set_vehicle_target.side_effect = accept
    marker = InteractiveMarker(name='uv_marker')
    marker.header.frame_id = 'world'
    server.insert(marker)
    server.setCallback(marker.name, lambda feedback: UI.vehicle_marker_processFeedback(ui, feedback))
    server.applyChanges()
    server.update_pub.publish.reset_mock()
    server.processFeedback(InteractiveMarkerFeedback(
        marker_name=marker.name, event_type=InteractiveMarkerFeedback.MOUSE_DOWN))

    for depth in (-.01, -.05, -.12):
        feedback = InteractiveMarkerFeedback(marker_name=marker.name, event_type=InteractiveMarkerFeedback.POSE_UPDATE)
        feedback.pose.position.z = depth
        server.processFeedback(feedback)
        assert backend.target_vehicle_pose.position.z == depth
    # A backend refresh and menu update must respect the same drag ownership.
    server.setPose(marker.name, backend.target_vehicle_pose)
    server.applyChanges()
    refreshed = copy.deepcopy(server.get(marker.name))
    refreshed.description = 'Updated menu marker'
    server.insert(refreshed)
    server.applyChanges()
    assert all(not call.args[0].poses and not call.args[0].markers
               for call in server.update_pub.publish.call_args_list)

    release = InteractiveMarkerFeedback(marker_name=marker.name, event_type=InteractiveMarkerFeedback.MOUSE_UP)
    release.pose.position.z = -3.
    server.processFeedback(release)
    poses = [pose for call in server.update_pub.publish.call_args_list for pose in call.args[0].poses]
    assert not poses  # The deferred full marker carries the same final pose.
    assert backend.target_vehicle_pose.position.z == -2.
    restored = [m for call in server.update_pub.publish.call_args_list for m in call.args[0].markers]
    assert [(m.description, m.pose.position.z) for m in restored] == [('Updated menu marker', -2.)]
    backend.plan_execute_selected.assert_not_called()
