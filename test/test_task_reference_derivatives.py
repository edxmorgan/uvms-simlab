import pytest
from types import SimpleNamespace
from simlab.robot import Robot, ControlSpace


def robot():
    r=SimpleNamespace(body_vel_command=[.15,0,.068,0,0,0],
        body_acc_command=[-.0016,.0093,0,0,0,0],
        arm=SimpleNamespace(q_command=[3.1,.7,.4,2.1],dq_command=[.1]*4,ddq_command=[.2]*4))
    r._clear_task_reference_derivatives=lambda:Robot._clear_task_reference_derivatives(r)
    r.ned_pose=[0.]*6
    r.normalize_angle=lambda target,current:Robot.normalize_angle(r,target,current)
    return r


@pytest.mark.parametrize('current',[False,True])
def test_endpoint_result_obeys_backend_target_admission_before_commands(current):
    from contextlib import contextmanager
    from pathlib import Path
    from unittest.mock import Mock
    import numpy as np
    from geometry_msgs.msg import Pose
    r=robot()
    pose=Pose();pose.orientation.w=1.;pose.position.z=-2.
    r.world_frame='world';r.prefix='robot_1_';r.node=Mock()
    r._pose_from_state_in_frame=lambda _:pose
    r.get_state=lambda:dict(q=r.arm.q_command)
    r.ik_joint_lower=np.array([1.,.01,.01,.01]);r.ik_joint_upper=np.array([5.5,3.4,3.4,5.7])
    r.ik_tool_axis=np.array([0.,0.,1.]);r.ik_align_vehicle_heading=False;r.ik_base_align_w=1.
    r.ik_position_tolerance=.01;r.ik_orientation_tolerance=.05
    r._ik_resource_directory=Path(__file__).resolve().parents[1]/'resource'
    r.task_vehicle_bounds_provider=lambda:np.array([[-25.,25.],[-25.,25.],[-8.,-.01]])
    r.endpoint_ik_name='endpoint_ik'
    r.execution_gate=SimpleNamespace(ready=lambda:True)
    r.authorize_motion=Mock();r.publish_commands=Mock();r.enable_planner_output=Mock()
    r.pose_command=['previous']*6
    original_joints=list(r.arm.q_command)
    inside=[]

    @contextmanager
    def admission():
        if not current:
            raise ValueError('Task target changed during endpoint planning')
        inside.append(True)
        yield
        inside.pop()

    def apply(*args,**kwargs):
        assert inside
        r.authorize_motion()
    r._accept_task_ik=Mock(side_effect=apply)
    callbacks=[]
    r._submit_planning_request=lambda kind,payload,apply,**kwargs:callbacks.append(apply) or True
    assert Robot.solve_inverse_kinematics_wrt_world_frame(r,pose,target_admission=admission)
    assert len(callbacks)==1
    callbacks[0](object())
    if current:
        r._accept_task_ik.assert_called_once()
        r.authorize_motion.assert_called_once_with()
    else:
        r._accept_task_ik.assert_not_called()
        r.authorize_motion.assert_not_called()
        assert any('Task target changed' in str(call) for call in r.node.get_logger().warning.call_args_list)
    r.publish_commands.assert_not_called()
    r.enable_planner_output.assert_not_called()
    assert r.pose_command==['previous']*6 and r.arm.q_command==original_joints


def test_switch_to_task_drops_old_trajectory_feedforward():
    r=robot()
    Robot.set_control_space(r,ControlSpace.TASK_SPACE)
    assert r.task_based_controller
    assert r.body_vel_command==[0.]*6 and r.body_acc_command==[0.]*6
    assert r.arm.dq_command==[0.]*4 and r.arm.ddq_command==[0.]*4
    assert r.arm.q_command==[3.1,.7,.4,2.1]


def test_reselecting_joint_mode_preserves_trajectory_derivatives():
    r=robot();before=r.body_vel_command.copy()
    r.control_space=ControlSpace.JOINT_SPACE
    Robot.set_control_space(r,ControlSpace.JOINT_SPACE)
    assert r.body_vel_command==before


def test_switching_back_to_joint_does_not_resume_an_old_timeline():
    r=robot()
    r.control_space=ControlSpace.TASK_SPACE
    r.vehicle_cart_traj=SimpleNamespace(active=True,execution_start=10.)
    Robot.set_control_space(r,ControlSpace.JOINT_SPACE)
    assert not r.vehicle_cart_traj.active and r.vehicle_cart_traj.execution_start is None
    assert r.body_vel_command==[0.]*6 and r.body_acc_command==[0.]*6
    assert r.arm.dq_command==[0.]*4 and r.arm.ddq_command==[0.]*4


@pytest.mark.parametrize('axis,conversion_ok,turns,collision_clear', [
    pytest.param([1.,0.,0.], True, 0, True, id='x-axis'),
    pytest.param([0.,1.,0.], True, 3, True, id='y-axis-positive-turns'),
    pytest.param([0.,0.,1.], True, -3, True, id='z-axis-negative-turns'),
    pytest.param([0.,0.,1.], False, 0, True, id='conversion-rejected'),
    pytest.param([0.,0.,1.], True, 0, False, id='collision-rejected'),
])
def test_accepted_ik_endpoint_clears_derivatives(axis, conversion_ok, turns, collision_clear):
    # Exercise the production acceptance path with frame conversion supplied.
    import numpy as np
    from unittest.mock import Mock
    from geometry_msgs.msg import Pose
    from scipy.spatial.transform import Rotation as R
    from simlab.motion_planning.kinematics.inverse.whole_body import EndpointIK
    from simlab.controller_profiles import ARM_DEFAULTS as P
    from pathlib import Path
    r=robot();r.world_frame='world';r.prefix='robot_1_'
    r.ned_pose[5]=turns*2*np.pi+.15
    r.node=Mock();r.get_state=lambda:{'q':r.arm.q_command}
    r.node.get_logger().is_enabled_for.return_value = True
    r.planner=Mock()
    current=Pose();current.orientation.w=1.;current.position.z=-2.
    r._pose_from_state_in_frame=lambda _:current
    r.endpoint_ik=EndpointIK(Path(__file__).resolve().parents[1]/'resource')
    r.endpoint_ik_name=r.endpoint_ik.registry_name
    r.fk_eval=r.endpoint_ik.fk
    r.ik_joint_lower=np.array([.01]*4);r.ik_joint_upper=np.array([6.27,3.4,3.4,5.7])
    r.ik_align_vehicle_heading=conversion_ok and collision_clear
    r.ik_tool_axis=np.array(axis);r.ik_base_align_w=1.;r.ik_position_tolerance=.01;r.ik_orientation_tolerance=.05
    pose=np.array(r.fk_eval(r.arm.q_command,P.base_T0_new,[0,0,-2,0,0,0],P.tipOffset)[-1]).ravel()
    target=Pose();target.position.x,target.position.y,target.position.z=pose[:3]
    target.orientation.w,target.orientation.x,target.orientation.y,target.orientation.z=pose[3:]
    r.world_nwu_to_map_ned=lambda **kwargs:(kwargs['xyz_world_nwu'],R.from_quat(np.array(kwargs['quat_world_wxyz'])[[1,2,3,0]]).as_euler('xyz'))
    r._vehicle_desired_pose_from_ik_ = 'previous marker'
    r.pose_command = [42.] * 6
    previous_joints = list(r.arm.q_command)
    if not conversion_ok:
        r.world_nwu_to_map_ned = lambda **kwargs: None
    r._ik_resource_directory = Path(__file__).resolve().parents[1]/'resource'
    r.execution_gate = Mock()
    r.authorize_motion = lambda: True
    r.enable_planner_output = Mock()
    r.task_vehicle_bounds_provider = lambda: np.array([[-25.,25.],[-25.,25.],[-8.,-.01]])
    r.task_motion_validator = Mock(side_effect=None if collision_clear else ValueError("blocked translation"))
    r._accept_task_ik = lambda request, result, **kwargs: Robot._accept_task_ik(r, request, result, **kwargs)
    # Test command acceptance independently of process scheduling.
    r._submit_planning_request = lambda kind, payload, apply, **kwargs: apply(r.endpoint_ik.solve_request(payload['request']))
    r.endpoint_ik.solve=Mock(wraps=r.endpoint_ik.solve)
    Robot.solve_inverse_kinematics_wrt_world_frame(r,target)
    assert r.endpoint_ik.solve.call_args.kwargs["base_align_weight"]==1.
    # The selected marker axis must reach the solver as the requested tool +Z.
    marker_rotation=R.from_quat(pose[[4,5,6,3]]).as_matrix()
    if r.ik_align_vehicle_heading:
        np.testing.assert_allclose(r.endpoint_ik.solve.call_args.kwargs['vehicle_heading'], marker_rotation @ axis)
    else:
        assert r.endpoint_ik.solve.call_args.kwargs['vehicle_heading'] is None
    np.testing.assert_allclose(r.endpoint_ik.solve.call_args.args[3][:,2],marker_rotation@axis,atol=1e-10)
    assert r.endpoint_ik.last_report['position_error_m']<1e-6
    assert r.endpoint_ik.last_report['orientation_error_rad']<1e-6
    import json
    logger = r.node.get_logger()
    records = [json.loads(call.args[0].split('[task_solver] ',1)[1])
               for call in logger.debug.call_args_list
               if call.args and str(call.args[0]).startswith('[task_solver] ')]
    assert len({record['request_id'] for record in records}) == 1
    assert [record['event'] for record in records] == ['input', 'solver_output',
        'accepted' if conversion_ok and collision_clear else 'rejected']
    assert records[1]['diagnostics']['attempt_details']
    assert records[0]['selected_marker_axis'] == axis
    if conversion_ok and collision_clear:
        vehicle, tool = r.planner.set_task_plan.call_args.args
        accepted_position = r._vehicle_desired_pose_from_ik_.position
        np.testing.assert_allclose(vehicle[0],
            [accepted_position.x, accepted_position.y, accepted_position.z])
        np.testing.assert_allclose(tool[0], pose[:3])
        assert vehicle.shape == tool.shape == (1, 3)
        assert r.planner.set_task_plan.call_args.kwargs == {'timed': False}
        assert abs(r.pose_command[5]-r.ned_pose[5]) <= np.pi
        # Branch selection must preserve the solved orientation exactly.
        solved = r.endpoint_ik.solve.call_args
        assert solved is not None
        np.testing.assert_allclose(R.from_euler('xyz',r.pose_command[3:]).as_matrix(),
            R.from_euler('xyz',r.world_nwu_to_map_ned(
                xyz_world_nwu=[0.,0.,0.], quat_world_wxyz=[
                    r._vehicle_desired_pose_from_ik_.orientation.w,
                    r._vehicle_desired_pose_from_ik_.orientation.x,
                    r._vehicle_desired_pose_from_ik_.orientation.y,
                    r._vehicle_desired_pose_from_ik_.orientation.z])[1]).as_matrix(),atol=1e-12)
        assert r.body_vel_command==[0.]*6 and r.arm.dq_command==[0.]*4
    else:
        assert r._vehicle_desired_pose_from_ik_ == 'previous marker'
        assert r.pose_command == [42.] * 6
        assert r.arm.q_command == previous_joints
        assert r.arm.dq_command == [.1] * 4


def joint_switch_fixture():
    from pathlib import Path
    from unittest.mock import Mock
    from simlab.motion_planning.kinematics.inverse.whole_body import EndpointIK
    from simlab.uvms_backend import UVMSBackendCore as B
    from simlab.robot import ControlMode
    from geometry_msgs.msg import TransformStamped
    from tf2_geometry_msgs import do_transform_pose
    from scipy.spatial.transform import Rotation as R
    r=robot();r.prefix='robot_1_';r.k_robot=0;r.map_frame='robot_1_map'
    r.task_based_controller=True;r.control_space=ControlSpace.TASK_SPACE;r.control_mode=ControlMode.PLANNER
    r.pose_command=[99.]*6;r.arm.q_command=[1.,1.,1.,1.]
    r.sim_reset_hold=False
    r.state={'pose':[1.,2.,3.,.2,-.1,.4],'q':[3.1,.7,.4,2.1],'status':'active'}
    r.get_state=lambda:r.state
    r.list_control_spaces=lambda:[m.value for m in ControlSpace]
    r.set_control_space=lambda name:Robot.set_control_space(r,name)
    r.fk_eval=EndpointIK(Path(__file__).resolve().parents[1]/'resource').fk
    r.abrupt_planner_stop=Mock();r.enable_planner_output=Mock()
    tf=TransformStamped();tf.transform.translation.x=8.;tf.transform.translation.y=-3.
    q=R.from_euler('z',.6).as_quat();tf.transform.rotation.x,tf.transform.rotation.y,tf.transform.rotation.z,tf.transform.rotation.w=q
    r.try_transform_pose=Mock(side_effect=lambda pose,**kw:do_transform_pose(pose,tf))
    b=B.__new__(B)
    b.world_frame='world'; b.vehicle_waypoint_missions={0:Mock()}; b.robot_selected=r
    b._robot_targets={0:[None,None,None]}
    return r,b


def test_joint_switch_holds_measured_state_and_rebases_markers():
    import numpy as np
    from simlab.uvms_backend import UVMSBackendCore as B
    from simlab.controller_profiles import ARM_DEFAULTS as P
    from simlab.utils.frames import PoseX
    from scipy.spatial.transform import Rotation as R
    r,b=joint_switch_fixture()
    assert B.set_robot_control_space(b,r,ControlSpace.JOINT_SPACE)[0]
    assert not r.task_based_controller
    np.testing.assert_array_equal(r.pose_command,r.state['pose'])
    np.testing.assert_array_equal(r.arm.q_command,r.state['q'])
    assert r.body_vel_command==[0.]*6 and r.body_acc_command==[0.]*6
    assert r.arm.dq_command==[0.]*4 and r.arm.ddq_command==[0.]*4
    assert r._arm_feedback_hold
    r.abrupt_planner_stop.assert_called_once_with(publish_zero=False)
    b.vehicle_waypoint_missions[0].stop.assert_called_once()
    # Nonidentity world/map transform and NED/NWU conversion must both apply.
    expected_map=PoseX.from_pose(xyz=r.state['pose'][:3],rot=r.state['pose'][3:],
        rot_rep='euler_xyz',frame='NED').get_pose_as_Pose_msg(frame='NWU')
    expected=r.try_transform_pose(expected_map)
    assert b.target_vehicle_pose==expected
    tool=b.target_arm_base_endeffector_pose
    local=np.array(r.fk_eval(r.state['q'],np.zeros(6),np.zeros(6),P.tipOffset)[-1]).ravel()
    np.testing.assert_allclose([tool.position.x,tool.position.y,tool.position.z],local[:3])
    actual_world=np.array([b.target_world_endeffector_pose.position.x,
        b.target_world_endeffector_pose.position.y,b.target_world_endeffector_pose.position.z])
    vehicle_rot=R.from_quat([expected.orientation.x,expected.orientation.y,expected.orientation.z,expected.orientation.w])
    arm_rot=R.from_euler('xyz',P.base_T0_new[3:])
    np.testing.assert_allclose(actual_world,np.array([expected.position.x,expected.position.y,expected.position.z])+
        vehicle_rot.apply(np.array(P.base_T0_new[:3])+arm_rot.apply(local[:3])),atol=1e-10)
    # The existing timer must not re-solve the held arm onto another IK branch.
    B.initialize_arm_target_from_feedback(b)
    np.testing.assert_array_equal(r.arm.q_command,r.state['q'])


@pytest.mark.parametrize('failure',['tf','nonfinite','inactive'])
def test_joint_switch_rejection_preserves_mode_and_goals(failure):
    from simlab.uvms_backend import UVMSBackendCore as B
    r,b=joint_switch_fixture()
    if failure=='tf':r.try_transform_pose.side_effect=None;r.try_transform_pose.return_value=None
    elif failure=='nonfinite':r.state['q'][0]=float('nan')
    else:r.state['status']='inactive'
    assert not B.set_robot_control_space(b,r,ControlSpace.JOINT_SPACE)[0]
    assert r.task_based_controller and r.pose_command==[99.]*6
    assert r.arm.q_command==[1.]*4 and b.target_vehicle_pose is None
    r.abrupt_planner_stop.assert_not_called()


def test_joint_markers_use_captured_targets_without_resubmitting_old_goal():
    from unittest.mock import Mock
    from geometry_msgs.msg import Pose
    from simlab.interactive_control import InteractiveControlsNode as UI
    b=SimpleNamespace(robot_selected=object(),target_vehicle_pose=Pose(),arm_base_target_frame='arm_base',
        target_arm_base_endeffector_pose=Pose(),_vehicle_desired_pose_from_ik_=Pose(),
        set_vehicle_target=Mock(),set_task_target_arm_base=Mock())
    b.target_vehicle_pose.position.x=4.;b._vehicle_desired_pose_from_ik_.position.x=99.
    u=SimpleNamespace(uvms_backend=b,uv_marker=SimpleNamespace(name='uv',pose=None),
        arm_base_task_marker=SimpleNamespace(name='arm',pose=None,header=SimpleNamespace(frame_id='')),server=Mock(),menu_handler=Mock(),
        _clear_markers=Mock(),_ensure_menu_control=Mock(),_configure_arm_marker_mode=Mock(),vehicle_marker_processFeedback=Mock(),
        arm_base_task_marker_processFeedback=Mock(),get_logger=Mock(return_value=Mock()))
    UI._apply_joint_control_mode(u,b.robot_selected,abort_motion=False)
    assert u.uv_marker.pose==b.target_vehicle_pose
    assert u.arm_base_task_marker.pose==b.target_arm_base_endeffector_pose
    b.set_vehicle_target.assert_not_called();b.set_task_target_arm_base.assert_not_called()


def test_reselecting_joint_space_does_not_discard_user_goal():
    from simlab.uvms_backend import UVMSBackendCore as B
    r,b=joint_switch_fixture();r.set_control_space(ControlSpace.JOINT_SPACE)
    assert B.set_robot_control_space(b,r,ControlSpace.JOINT_SPACE)[0]
    assert r.pose_command==[99.]*6
    r.abrupt_planner_stop.assert_not_called()


def test_unselected_robot_joint_switch_preserves_selected_robot_targets():
    from unittest.mock import Mock
    from simlab.uvms_backend import UVMSBackendCore as B
    from geometry_msgs.msg import Pose
    r,b=joint_switch_fixture()
    selected=SimpleNamespace(k_robot=1)
    b.robot_selected=selected
    sentinel=Pose(); sentinel.position.x=19.
    b._robot_targets[1]=[sentinel,Pose(),Pose()]
    b.on_targets_reset=Mock()
    assert B.set_robot_control_space(b,r,ControlSpace.JOINT_SPACE)[0]
    assert b.robot_selected is selected
    assert b.target_vehicle_pose.position.x==19.
    assert b.get_robot_targets(r)[0]!=sentinel
    b.on_targets_reset.assert_not_called()
