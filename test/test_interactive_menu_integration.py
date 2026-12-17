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


def test_video_menu_is_a_thin_view_of_backend_lifecycle():
    from simlab.rviz_capture import RecordingMenu
    from simlab.recording_coordinator import RecordingState as State
    coordinator = NS(state=State.IDLE, mode=None, start=Mock(), stop=Mock())
    menu = MH()
    view = RecordingMenu(Mock(), menu, Mock(), menu.insert('Data Recording'), NS(recording=coordinator))
    assert menu.entry_contexts_[view.both_start].visible
    menu.entry_contexts_[view.both_start].feedback_cb(feedback(view.both_start))
    coordinator.start.assert_called_once_with('both')
    coordinator.state, coordinator.mode = State.STARTING_VIDEO, 'both'
    view.update()
    assert menu.entry_contexts_[view.cancel_handle].visible
    assert not menu.entry_contexts_[view.both_start].visible
    menu.entry_contexts_[view.cancel_handle].feedback_cb(feedback(view.cancel_handle))
    coordinator.stop.assert_called_once_with()
    coordinator.state = State.RECORDING
    view.update()
    assert menu.entry_contexts_[view.both_stop].visible
    assert not any(entry.title == 'Start Video (MP4)' for entry in menu.entry_contexts_.values())
    assert not hasattr(view, 'worker')
    assert not hasattr(view, 'client')


@pytest.mark.parametrize('index',[0,1,2])
def test_axis_menu_sets_real_backend_setting(ui,index):
    ui.uvms_backend.set_robot_ik_tool_axis.side_effect=lambda r,a:Backend.set_robot_ik_tool_axis(NS(_notify_state_changed=Mock()),r,a)
    h=list(ui.axis_menu_map)[index]
    UI.toggle_endeffector_axis_align(ui,feedback(h))
    np.testing.assert_array_equal(ui.uvms_backend.robot_selected.ik_tool_axis,np.eye(3)[index])
    assert ui.menu_handler.getCheckState(h)==MH.CHECKED


def test_alignment_toggle_uses_robot_state_not_stale_checkbox(ui):
    ui.uvms_backend.set_robot_ik_base_align_weight.side_effect=lambda r,w:Backend.set_robot_ik_base_align_weight(NS(_notify_state_changed=Mock()),r,w)
    h=list(ui.axis_menu_map)[-1];ui.menu_handler.setCheckState(h,MH.UNCHECKED)
    UI.toggle_align_with_base_weight(ui,feedback(h))
    assert ui.uvms_backend.robot_selected.ik_base_align_w==0
    UI.toggle_align_with_base_weight(ui,feedback(h))
    assert ui.uvms_backend.robot_selected.ik_base_align_w==1


def test_robot_refresh_restores_ik_and_grasper_checks(ui):
    robot=ui.uvms_backend.robot_selected;robot.ik_tool_axis=np.array([1.,0.,0.]);robot.ik_base_align_w=0
    ui._refresh_robot_menu_state(0)
    assert [ui.menu_handler.getCheckState(h) for h in ui.axis_menu_map]==[MH.CHECKED,MH.UNCHECKED,MH.UNCHECKED,MH.UNCHECKED]
    assert [ui.menu_handler.getCheckState(h) for h in ui.grasp_menu_map]==[MH.CHECKED,MH.UNCHECKED]


@pytest.mark.parametrize('method,field,backend',[
 ('switch_controller_type','controller_menu_map','set_robot_controller'),
 ('switch_planner_type','planner_menu_map','set_robot_planner'),
 ('switch_task_planner_type','task_planner_menu_map','set_robot_task_planner'),
 ('switch_control_space_type','control_space_menu_map','set_robot_control_space'),
 ('switch_csv_playback_profile','csv_profile_menu_map','select_replay_profile'),
 ('grasper_callback','grasp_menu_map','command_grasper')])
@pytest.mark.parametrize('success',[False,True])
def test_selection_dispatch_and_rejection(ui,method,field,backend,success):
    mapping=getattr(ui,field);h=next(iter(mapping));ui.menu_handler.setCheckState(h,MH.UNCHECKED)
    call=getattr(ui.uvms_backend,backend);call.return_value=(success,'result')
    getattr(UI,method)(ui,feedback(h))
    call.assert_called_once_with(ui.uvms_backend.robot_selected,mapping[h])
    assert ui.menu_handler.getCheckState(h)==(MH.CHECKED if success else MH.UNCHECKED)


def test_waypoint_add_delete_dispatch(ui):
    ui.uvms_backend.add_vehicle_waypoint_for_robot.return_value=(True,'ok')
    UI.add_vehicle_waypoint(ui,feedback())
    ui.uvms_backend.add_vehicle_waypoint_for_robot.assert_called_once_with(ui.uvms_backend.robot_selected)
    ui.delete_vehicle_waypoint_menu_map={42:(0,3)}
    UI.delete_vehicle_waypoint(ui,feedback(42))
    ui.uvms_backend.remove_vehicle_waypoint_for_robot.assert_called_once_with(0,3)


def test_dynamics_menu_follows_confirmed_backend_profile(ui):
    h=next(iter(ui.dynamics_profile_menu_map));ui.menu_handler.setCheckState(h,MH.UNCHECKED)
    ui.uvms_backend.set_robot_dynamics_profile.return_value=(True,'pending')
    UI.switch_dynamics_profile(ui,feedback(h))
    ui.uvms_backend.set_robot_dynamics_profile.assert_called_once_with(
        ui.uvms_backend.robot_selected, ui.dynamics_profile_menu_map[h])
    assert ui.menu_handler.getCheckState(h)==MH.UNCHECKED
    ui.uvms_backend.robot_selected.active_dynamics_profile=ui.dynamics_profile_menu_map[h]
    ui._refresh_robot_menu_state(0)
    assert ui.menu_handler.getCheckState(h)==MH.CHECKED


def test_recording_menu_uses_authoritative_status(ui):
    UI.start_mcap_recording(ui,feedback())
    ui.uvms_backend.start_mcap_recording.assert_called_once_with()
    ui.uvms_backend.recording=NS(active=True,mode='mcap',state=NS(value='recording'))
    UI._set_mcap_recording_menu_state(ui, True)
    assert ui.menu_handler.getCheckState(ui.start_recording_handle)==MH.NO_CHECKBOX
    assert not ui.menu_handler.entry_contexts_[ui.start_recording_handle].visible
    assert ui.menu_handler.entry_contexts_[ui.stop_recording_handle].visible
    UI.stop_mcap_recording(ui,feedback())
    ui.uvms_backend.stop_mcap_recording.assert_called_once_with()
    ui.uvms_backend.recording=NS(active=False,mode=None,state=NS(value='idle'))
    UI._set_mcap_recording_menu_state(ui, False)
    assert ui.menu_handler.getCheckState(ui.stop_recording_handle)==MH.NO_CHECKBOX
    assert ui.menu_handler.entry_contexts_[ui.start_recording_handle].visible
    assert not ui.menu_handler.entry_contexts_[ui.stop_recording_handle].visible
    assert not hasattr(ui, 'mcap_recording_active')


@pytest.mark.parametrize('axis',[None,[1,1,0],[0,0,0],[float('nan'),0,1]])
def test_invalid_axis_does_not_change_setting(axis):
    robot=NS(ik_tool_axis=np.array([0,0,1]))
    assert not Backend.set_robot_ik_tool_axis(None,robot,axis)[0]
    np.testing.assert_array_equal(robot.ik_tool_axis,[0,0,1])


def test_arm_marker_offers_only_supported_dofs_and_restores_task_rotation():
    import copy
    from geometry_msgs.msg import Pose
    from visualization_msgs.msg import InteractiveMarkerControl as C
    from simlab.utils.interactive_markers import make_UVMS_Dof_Marker
    marker=make_UVMS_Dof_Marker('arm','arm','base','arm_task',False,
        C.MOVE_ROTATE_3D,Pose(),.2,show_6dof=True)
    node=NS(arm_base_task_marker=marker,_arm_full_controls=copy.deepcopy(marker.controls))
    UI._configure_arm_marker_mode(node,False)
    assert marker.controls[0].interaction_mode==C.MOVE_3D
    assert all(c.interaction_mode!=C.ROTATE_AXIS for c in marker.controls)
    UI._configure_arm_marker_mode(node,True)
    assert sum(c.interaction_mode==C.ROTATE_AXIS for c in marker.controls)==3
    assert marker.controls[0].interaction_mode==C.MOVE_ROTATE_3D


def test_new_vehicle_marker_goal_projects_to_joint_mode_heading():
    from geometry_msgs.msg import Pose
    from scipy.spatial.transform import Rotation as R
    import copy
    goal=Pose();goal.position.x=5.
    q=R.from_euler('xyz',[.3,-.2,.7]).as_quat()
    goal.orientation.x,goal.orientation.y,goal.orientation.z,goal.orientation.w=q
    b=Backend.__new__(Backend)
    b._robot_targets={}
    b.arm_base_wrt_vehicle_center_Pose=Pose()
    b._clip_pose_to_environment_bounds=lambda p:(copy.deepcopy(p),False)
    robot=NS(k_robot=0,task_based_controller=False,prefix='robot_1_')
    b.robot_selected=robot
    assert Backend.set_vehicle_target(b,robot,goal)[0]
    q=b.target_vehicle_pose.orientation
    np.testing.assert_allclose(R.from_quat([q.x,q.y,q.z,q.w]).as_euler('xyz'),[0,0,.7],atol=1e-12)
    assert b.target_vehicle_pose.position.x==5.
    assert goal.orientation.x!=0  # caller's captured hold pose not mutated


def test_sensor_noise_menu_uses_confirmed_state(ui):
    ui.sensor_noise_menu_map = {ui.menu_handler.insert(label): value
                                for label, value in (("On", True), ("Off", False))}
    ui._sensor_noise_menu_state = None
    robot = ui.uvms_backend.robot_selected
    robot.sensor_noise_enabled = True
    on, off = ui.sensor_noise_menu_map
    UI._refresh_sensor_noise_menu(ui)
    assert ui.menu_handler.getCheckState(on) == MH.CHECKED
    UI.set_sensor_noise(ui, feedback(off))
    robot.set_sensor_noise.assert_called_once_with(False)
    assert ui.menu_handler.getCheckState(on) == MH.CHECKED
    robot.sensor_noise_enabled = False
    UI._refresh_sensor_noise_menu(ui)
    assert ui.menu_handler.getCheckState(off) == MH.CHECKED
    count = ui.server.applyChanges.call_count
    UI._refresh_sensor_noise_menu(ui)
    assert ui.server.applyChanges.call_count == count
    robot.sensor_noise_enabled = None
    UI._refresh_sensor_noise_menu(ui)
    assert all(ui.menu_handler.getCheckState(h) == MH.UNCHECKED
               for h in (on, off))


def test_task_planner_selection_and_robot_refresh_keep_only_planner_checks(ui):
    backend=ui.uvms_backend
    body=next(h for h,n in ui.task_planner_menu_map.items() if n=='WholeBodyRRTConnect')
    endpoint=next(h for h,n in ui.task_planner_menu_map.items() if n=='endpoint')
    backend.set_robot_task_planner.return_value=(True,'selected')
    # Readiness is an API concern and does not create menu state or require
    # another selection. Check states follow the selected planner only.
    backend.task_planner_status.return_value=dict(name='WholeBodyRRTConnect',ready=False,preparing=False)
    UI.switch_task_planner_type(ui,feedback(body))
    backend.set_robot_task_planner.assert_called_once_with(backend.robot_selected,'WholeBodyRRTConnect')
    assert ui.menu_handler.getCheckState(body)==MH.CHECKED
    assert ui.menu_handler.getCheckState(endpoint)==MH.UNCHECKED
    backend.task_planner_status.return_value=dict(name='WholeBodyRRTConnect',ready=True,preparing=False)
    UI._refresh_robot_menu_state(ui,0)
    assert ui.menu_handler.getCheckState(body)==MH.CHECKED
    backend.robot_selected.k_robot=1
    backend.task_planner_status.return_value=dict(name='endpoint',ready=True,preparing=False)
    UI._refresh_robot_menu_state(ui,1)
    assert ui.menu_handler.getCheckState(body)==MH.UNCHECKED
    assert ui.menu_handler.getCheckState(endpoint)==MH.CHECKED
    ui.server.setPose.assert_not_called()


def test_sensor_noise_refresh_does_not_poll_planner_preparation(ui):
    ui.sensor_noise_menu_map={ui.menu_handler.insert('off'):False}
    ui._sensor_noise_menu_state=None
    ui.uvms_backend.robot_selected.sensor_noise_enabled=False
    UI._refresh_sensor_noise_menu(ui)
    ui.uvms_backend.task_planner_status.assert_not_called()
    ui.server.applyChanges.reset_mock()
    UI._refresh_sensor_noise_menu(ui)
    ui.server.applyChanges.assert_not_called()


def test_robot_refresh_restores_ik_checks(ui):
    robot=ui.uvms_backend.robot_selected;robot.ik_tool_axis=np.array([1.,0.,0.]);robot.ik_base_align_w=0
    ui._refresh_robot_menu_state(0)
    assert [ui.menu_handler.getCheckState(h) for h in ui.axis_menu_map]==[MH.CHECKED,MH.UNCHECKED,MH.UNCHECKED,MH.UNCHECKED]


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


@pytest.mark.parametrize('event', [0, 2, 3, 4])
def test_task_marker_non_pose_events_do_not_restore_stale_goals(ui, event):
    from visualization_msgs.msg import InteractiveMarkerFeedback
    assert event != InteractiveMarkerFeedback.POSE_UPDATE
    UI.world_task_marker_processFeedback(ui, NS(event_type=event))
    ui.uvms_backend.robot_selected.try_transform_pose.assert_not_called()
    ui.uvms_backend.set_task_target_world.assert_not_called()


@pytest.mark.parametrize('setter', ['set_vehicle_target', 'set_task_target_world', 'set_task_target_arm_base'])
def test_scene_transition_rejects_target_edits(setter):
    backend = NS(scene_transition=True)
    assert not getattr(Backend, setter)(backend, None, None)[0]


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


def test_robot_scoped_targets_commit_derived_world_pose_without_changing_selection():
    from geometry_msgs.msg import Pose
    from scipy.spatial.transform import Rotation
    backend = Backend.__new__(Backend)
    backend._robot_targets = {}
    first = NS(k_robot=0, prefix='robot_1_', task_based_controller=False)
    second = NS(k_robot=1, prefix='robot_2_', task_based_controller=False)
    backend.robot_selected = first
    backend.on_targets_reset = Mock()
    backend.arm_base_wrt_vehicle_center_Pose = Pose()
    backend.arm_base_wrt_vehicle_center_Pose.position.x = .2
    backend.fcl_world = NS(enforce_bounds=lambda xyz: xyz)
    before = backend.get_robot_targets(first)
    arm = Pose(); arm.position.x = .4
    backend._targets_for_robot(second)[1] = arm
    target = Pose(); target.position.x = 3.
    q = Rotation.from_euler('z', np.pi / 2).as_quat()
    target.orientation.x, target.orientation.y, target.orientation.z, target.orientation.w = q
    assert backend.set_vehicle_target(second, target)[0]
    assert backend.robot_selected is first
    assert backend.get_robot_targets(first) == before
    backend.on_targets_reset.assert_not_called()
    world = backend.get_robot_targets(second)[2]
    np.testing.assert_allclose([world.position.x, world.position.y, world.position.z], [3., .6, 0.], atol=1e-12)
    snapshot = backend.get_robot_targets(second)
    snapshot[0].position.x = 99.
    assert backend.get_robot_targets(second)[0].position.x == 3.


@pytest.mark.parametrize('field,value', [('x', float('nan')), ('x', float('inf')), ('quaternion', 0.)])
def test_invalid_pose_is_rejected_before_target_commit(field, value):
    from geometry_msgs.msg import Pose
    backend = Backend.__new__(Backend)
    backend._robot_targets = {}
    robot = NS(k_robot=0, prefix='robot_1_')
    backend.robot_selected = robot
    backend.fcl_world = NS(enforce_bounds=Mock(side_effect=lambda xyz: xyz))
    backend.on_targets_reset = Mock()
    before = backend.get_robot_targets(robot)
    pose = Pose()
    if field == 'x':
        pose.position.x = value
    else:
        pose.orientation.w = value
    assert not backend.set_task_target_world(robot, pose)[0]
    assert backend.get_robot_targets(robot) == before
    backend.fcl_world.enforce_bounds.assert_not_called()
    backend.on_targets_reset.assert_not_called()


def test_feedback_release_authorizes_hold_and_raw_release_only_resumes_plant():
    backend = Backend.__new__(Backend)
    backend.node = Mock()
    backend.robot_selected = object()
    robot = NS(prefix='robot_1_', k_robot=1, sim_reset_hold=False,
        control_mode=ControlMode.PLANNER, execution_gate=NS(ready=lambda: True),
        set_control_mode=Mock(), hold_current_state_with_feedback=Mock(),
        authorize_motion=Mock(return_value=True), release_simulation=Mock(return_value=True))
    assert backend.release_robot_simulation(robot)
    robot.hold_current_state_with_feedback.assert_called_once()
    robot.authorize_motion.assert_called_once()
    robot.release_simulation.assert_not_called()
    assert backend.release_robot_simulation(robot, feedback_hold=False)
    robot.release_simulation.assert_called_once_with()
    assert backend.robot_selected is not robot


def test_plan_execute_returns_actual_task_admission():
    backend = Backend.__new__(Backend)
    backend.node = Mock()
    robot = NS(k_robot=1, prefix='robot_2_', controller_name='PID',
        control_mode=ControlMode.PLANNER, task_based_controller=True)
    backend.plan_task_trajectory = Mock(return_value=False)
    assert not backend.plan_execute_robot(robot)
    backend.plan_task_trajectory.assert_called_once_with(robot)
    assert not hasattr(robot, 'motion_request_revision')


def test_recorder_menu_and_api_delegate_to_the_same_backend_owner():
    backend = Backend.__new__(Backend)
    backend.recording = Mock(recorder_recording=False)
    backend.recording.start.return_value = True
    backend.recording.stop.return_value = True
    backend.mcap_recording_active = False
    backend.on_targets_reset = Mock()
    assert backend.stop_mcap_recording()
    backend.recording.stop.assert_called_once_with(on_success=None)
    assert backend.start_mcap_recording()
    backend.recording.start.assert_called_once_with('mcap', on_success=None)
    backend.recording.recorder_recording = True
    backend._recording_state_changed()
    assert backend.mcap_recording_active
    backend.on_targets_reset.assert_called_once()
    response = NS()
    backend._backend_robot_command_callback(NS(command='stop_mcap_recording'), response)
    assert response.success
    assert backend.recording.stop.call_count == 2


@pytest.mark.parametrize('command, mode', [
    ('start_mcap_recording', 'mcap'),
    ('start_synchronized_recording', 'both'),
    ('start_video_recording', 'both'),
    ('save_rviz_picture', 'picture'),
])
def test_recording_api_start_routes_to_the_single_owner(command, mode):
    backend = Backend.__new__(Backend)
    backend.recording = Mock()
    backend.recording.start.return_value = True
    response = NS()
    backend._backend_robot_command_callback(NS(command=command), response)
    assert response.success
    assert backend.recording.start.call_args.args == (mode,)
    backend.recording.stop.assert_not_called()


@pytest.mark.parametrize('command', ['stop_recording', 'stop_mcap_recording'])
def test_recording_api_stop_and_rejection_use_the_same_owner(command):
    backend = Backend.__new__(Backend)
    backend.recording = Mock()
    backend.recording.stop.return_value = False
    response = NS()
    backend._backend_robot_command_callback(NS(command=command), response)
    assert not response.success
    backend.recording.stop.assert_called_once()
    backend.recording.start.assert_not_called()


@pytest.mark.parametrize('command', ['stop_recording', 'stop_mcap_recording'])
@pytest.mark.parametrize('expected, accepted', [('active-session', True), ('old-session', False)])
def test_recording_api_conditional_stop_checks_session_identity(command, expected, accepted):
    backend = Backend.__new__(Backend)
    backend.recording = Mock(session_id='active-session')
    backend.recording.stop.return_value = True
    response = NS()
    backend._backend_robot_command_callback(NS(command=command, name=expected), response)
    assert response.success is accepted
    assert backend.recording.stop.called is accepted


def test_plan_execute_rejects_failed_controller_activation():
    backend = Backend.__new__(Backend)
    backend.node = Mock()
    backend.plan_task_trajectory = Mock()
    robot = NS(controller_name='PID', control_mode=ControlMode.TELEOP,
        set_controller=Mock(return_value=False), task_based_controller=True)
    assert not backend.plan_execute_robot(robot)
    backend.plan_task_trajectory.assert_not_called()


def test_waypoint_menu_reuses_handles_until_robot_or_pose_changes(ui):
    from geometry_msgs.msg import Pose
    waypoint=Pose()
    mission=NS(waypoints=[waypoint])
    ui.uvms_backend.selected_vehicle_waypoint_mission.return_value=mission
    ui.delete_vehicle_waypoint_handles=[]
    ui.delete_vehicle_waypoint_menu_map={}
    ui.delete_vehicle_waypoint_parent_handle=ui.menu_handler.insert('delete')
    ui.delete_vehicle_waypoint=Mock()
    UI._refresh_vehicle_waypoint_delete_menu(ui)
    original=ui.delete_vehicle_waypoint_handles.copy()
    for _ in range(20):
        UI._refresh_vehicle_waypoint_delete_menu(ui)
    assert ui.delete_vehicle_waypoint_handles==original
    waypoint.position.x=.5  # Same count; changed content must still refresh.
    UI._refresh_vehicle_waypoint_delete_menu(ui)
    changed=ui.delete_vehicle_waypoint_handles.copy()
    assert changed!=original
    ui.uvms_backend.robot_selected.k_robot=1
    UI._refresh_vehicle_waypoint_delete_menu(ui)
    assert ui.delete_vehicle_waypoint_handles!=changed


def test_robot_state_api_is_scoped_authoritative_and_side_effect_free():
    import copy
    import json
    from geometry_msgs.msg import Pose
    from simlab.vehicle_waypoint_mission import VehicleWaypointMission
    backend=Backend.__new__(Backend)
    backend._robot_targets={}
    backend.robot_selected=NS(k_robot=0)
    backend.mcap_recording_active=True
    backend.recording=NS(snapshot=lambda:dict(state='recording',mode='mcap'))
    replay=NS(recording_enabled=lambda:False, profile_name='captured', list_profiles=lambda:['captured','reference'], load_profile=Mock())
    robot=NS(k_robot=1, prefix='robot_2_', controller_name='PID', planner_name='Bitstar',
        ik_align_vehicle_heading=False,
        planning_client=NS(ready=Mock(return_value=True)),
        control_space=ControlSpace.JOINT_SPACE, active_dynamics_profile='model',
        controller_instance=lambda name:replay, list_controllers=lambda:['PID','SMC'],
        list_planners=lambda:['Bitstar'], list_control_spaces=lambda:['joint_space','task_space'],
        list_dynamics_profiles=lambda:['model'], set_controller=Mock())
    backend.robots=[backend.robot_selected,robot]
    waypoint=Pose();waypoint.position.x=2.
    backend.vehicle_waypoint_missions={1:VehicleWaypointMission(robot.prefix,waypoints=[waypoint])}
    targets_before=copy.deepcopy(backend._robot_targets)
    response=NS()
    backend._backend_robot_command_callback(NS(command='get_state',robot_index=1),response)
    assert response.success
    snapshot=json.loads(response.message)
    assert snapshot['selected_robot_index']==0 and snapshot['robot_index']==1
    assert snapshot['available']['controllers']==robot.list_controllers()
    assert snapshot['available']['replay_profiles']==['captured','reference']
    assert snapshot['waypoints'][0]['position']==[2.,0.,0.]
    assert snapshot['recording'] and snapshot['controller']=='PID'
    assert snapshot['task_planner_ready']
    robot.planning_client.ready.return_value = False
    backend._backend_robot_command_callback(NS(command='get_state',robot_index=1),response)
    assert response.success and not json.loads(response.message)['task_planner_ready']
    assert backend._robot_targets==targets_before
    assert backend.robot_selected.k_robot==0
    robot.set_controller.assert_not_called()
    replay.load_profile.assert_not_called()


def test_vehicle_drag_updates_target_without_reapplying_gui():
    import copy
    from geometry_msgs.msg import Pose
    backend = Backend.__new__(Backend)
    backend._robot_targets = {}
    backend.arm_base_wrt_vehicle_center_Pose = Pose()
    backend._clip_pose_to_environment_bounds = lambda pose: (copy.deepcopy(pose), False)
    robot = NS(k_robot=0, task_based_controller=False, prefix='robot_1_')
    backend.robot_selected = robot
    backend.on_targets_reset = Mock()
    goal = Pose()
    goal.orientation.w = 1.
    for position in np.linspace(0., 1., 30):
        goal.position.x = float(position)
        assert backend.set_vehicle_target(robot, goal, notify_view=False)[0]
    assert backend.target_vehicle_pose.position.x == 1.
    backend.on_targets_reset.assert_not_called()
    assert backend.set_vehicle_target(robot, goal)[0]
    backend.on_targets_reset.assert_called_once()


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


def test_control_space_menu_survives_removal_of_originating_marker(ui):
    # Match the real MenuHandler lifecycle: backend refresh removes the vehicle
    # marker and reApply drops it from managed_markers_ before this callback resumes.
    from visualization_msgs.msg import InteractiveMarker
    vehicle = InteractiveMarker(name='uv_marker')
    arm = InteractiveMarker(name='arm_base_task_marker')
    markers = {vehicle.name: vehicle, arm.name: arm}
    ui.server.get.side_effect = markers.get
    ui.menu_handler.apply(ui.server, vehicle.name)
    ui.menu_handler.apply(ui.server, arm.name)

    def switch(robot, space):
        del markers[vehicle.name]
        ui.menu_handler.reApply(ui.server)
        robot.control_space = space
        return True, 'switched'

    ui.uvms_backend.set_robot_control_space.side_effect = switch
    handle = next(iter(ui.control_space_menu_map))
    event = feedback(handle)
    event.marker_name = vehicle.name
    UI.switch_control_space_type(ui, event)
    assert vehicle.name not in ui.menu_handler.managed_markers_
    assert arm.name in ui.menu_handler.managed_markers_
    assert ui.menu_handler.getCheckState(handle) == MH.CHECKED


def test_heading_menu_uses_selected_robot_state_and_refreshes(ui):
    robot = ui.uvms_backend.robot_selected
    ui.uvms_backend.set_robot_ik_align_vehicle_heading.side_effect = lambda r, enabled: Backend.set_robot_ik_align_vehicle_heading(
        NS(_notify_state_changed=Mock()), r, enabled)
    for expected in (True, False):
        UI.toggle_ik_align_vehicle_heading(ui, feedback(ui.align_vehicle_heading_handle))
        assert robot.ik_align_vehicle_heading is expected
        ui._refresh_robot_menu_state(0)
        assert (ui.menu_handler.getCheckState(ui.align_vehicle_heading_handle) == MH.CHECKED) is expected


def test_heading_api_rejects_nonboolean_without_mutation():
    robot = NS(ik_align_vehicle_heading=False)
    backend = NS(_notify_state_changed=Mock())
    assert not Backend.set_robot_ik_align_vehicle_heading(backend, robot, 'on')[0]
    assert not robot.ik_align_vehicle_heading
    backend._notify_state_changed.assert_not_called()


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
