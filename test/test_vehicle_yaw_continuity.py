import numpy as np

from scipy.spatial.transform import Rotation as R

from simlab.robot import Robot, yaw_only_quat_wxyz


def test_vehicle_command_yaw_unwraps_against_previous_command():
    robot = Robot.__new__(Robot)
    robot.ned_pose = [0.0, 0.0, 0.0, 0.0, 0.0, -2.10]
    robot._last_vehicle_cmd_yaw = None
    robot._last_vehicle_target_yaw = None
    robot._last_vehicle_cmd_yaw_step = 0.0

    max_step = 0.02
    first = robot.continuous_vehicle_command_yaw(0.852, fallback_yaw=robot.ned_pose[5], max_step=max_step)
    second = robot.continuous_vehicle_command_yaw(-5.046, fallback_yaw=robot.ned_pose[5], max_step=max_step)
    third = robot.continuous_vehicle_command_yaw(0.877, fallback_yaw=robot.ned_pose[5], max_step=max_step)

    assert abs(first - robot.ned_pose[5]) <= max_step + 1e-12
    assert abs(second - first) <= max_step + 1e-12
    assert abs(third - second) <= max_step + 1e-12
    assert first > robot.ned_pose[5]
    assert second > first
    assert third > second


def test_vehicle_reference_pose_unwraps_before_controller_dispatch():
    robot = Robot.__new__(Robot)
    robot.ned_pose = [0.0, 0.0, 0.0, 0.0, 0.0, -2.107]
    robot._last_vehicle_cmd_yaw = None
    robot._last_vehicle_target_yaw = None
    robot._last_vehicle_cmd_yaw_step = 0.0
    positive_branch = np.zeros(6)
    negative_branch = np.zeros(6)
    positive_branch[5] = 0.852
    negative_branch[5] = -5.046

    first = robot.continuous_vehicle_reference_pose(positive_branch, fallback_yaw=robot.ned_pose[5])
    second = robot.continuous_vehicle_reference_pose(negative_branch, fallback_yaw=robot.ned_pose[5])

    assert abs((first[5] - robot.ned_pose[5]) - 2.959) < 1e-6
    assert abs(second[5] - first[5]) < 0.5
    assert second[5] > 0.0
    assert negative_branch[5] == -5.046


def test_vehicle_command_yaw_keeps_shortest_turn_when_direction_changes():
    robot = Robot.__new__(Robot)
    robot.ned_pose = [0.0, 0.0, 0.0, 0.0, 0.0, 2.0]
    robot._last_vehicle_cmd_yaw = 2.0
    robot._last_vehicle_target_yaw = 2.0
    robot._last_vehicle_cmd_yaw_step = 0.02

    command = robot.continuous_vehicle_command_yaw(0.0, fallback_yaw=robot.ned_pose[5], max_step=0.02)

    assert command < 2.0
    assert abs(command - 1.98) < 1e-12
    assert robot._last_vehicle_cmd_yaw_step < 0.0


def test_planner_yaw_only_quaternion_removes_transient_roll_pitch():
    quat_xyzw = R.from_euler("xyz", [0.2, -0.25, 1.1]).as_quat()
    quat_wxyz = [quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]]

    projected = yaw_only_quat_wxyz(quat_wxyz)
    projected_xyzw = [projected[1], projected[2], projected[3], projected[0]]
    roll, pitch, yaw = R.from_quat(projected_xyzw).as_euler("xyz", degrees=False)

    assert abs(roll) < 1e-12
    assert abs(pitch) < 1e-12
    assert abs(yaw - 1.1) < 1e-12


def test_planned_goal_turn_crosses_pi_on_shortest_arc_with_consistent_rates():
    from simlab.motion_planning.trajectory_generators.vehicle_reference import (
        calculate_vehicle_reference, VehicleReferenceTrajectory)
    initial_yaw, goal_yaw = np.pi-.05, -np.pi+.05
    positions = np.array([[0., 0., -1.], [0., 0., -1.]])
    rotations = R.from_euler('z', [initial_yaw, goal_yaw]).as_quat()[:, [3, 0, 1, 2]]
    path = np.column_stack((positions, rotations))
    settings = dict(current_position=positions[0].tolist(), target_position=positions[-1].tolist(),
        intermediate_positions=[], current_velocity=[0.]*3, current_acceleration=[0.]*3,
        target_velocity=[0.]*3, target_acceleration=[0.]*3,
        max_velocity=[.15]*3, max_acceleration=[.2]*3, max_jerk=[1.]*3)
    angular_limits = dict(velocity=[.3]*3, acceleration=[.2]*3, jerk=[1.]*3)
    trajectory = VehicleReferenceTrajectory(calculate_vehicle_reference(settings, path, 'goal', angular_limits, horizontal_resolution_m=.01))
    times = np.linspace(0., trajectory.duration, 101)
    samples = [trajectory.sample(t) for t in times]
    yaw = np.unwrap([R.from_quat(sample.vehicle_pose[[4, 5, 6, 3]]).as_euler('xyz')[2]
                     for sample in samples])
    np.testing.assert_allclose(yaw[-1]-yaw[0], .1, atol=1e-12)
    assert np.all(np.diff(yaw) >= -1e-12)
    assert max(abs(sample.body_velocity[5]) for sample in samples) > .01
    assert max(abs(sample.body_velocity[5]) for sample in samples) <= .3+1e-12
    for t in times[1:-1:7]:
        h = 1e-5
        a, b, c = [trajectory.sample(t+offset) for offset in (-h, 0., h)]
        angular_rate = (R.from_quat(a.vehicle_pose[[4, 5, 6, 3]]).inv()
                        * R.from_quat(c.vehicle_pose[[4, 5, 6, 3]])).as_rotvec()/(2*h)*[1., -1., -1.]
        np.testing.assert_allclose(b.body_velocity[3:], angular_rate, atol=1e-9)
        np.testing.assert_allclose(b.body_acceleration,
            (c.body_velocity-a.body_velocity)/(2*h), atol=1e-9)
    np.testing.assert_allclose(samples[-1].body_velocity, 0., atol=1e-12)
    np.testing.assert_allclose(samples[-1].body_acceleration, 0., atol=1e-12)


def test_waypoint_completion_uses_measured_yaw_and_speed_not_blend():
    from types import SimpleNamespace
    from simlab.uvms_backend import UVMSBackendCore as B
    from geometry_msgs.msg import Pose
    m={'distance_m':.01,'linear_speed_mps':0.,'yaw_error_rad':.4,'yaw_blend':1.,'yaw_blend_threshold':.98}
    backend=SimpleNamespace(_robot_waypoint_tracking_metrics=lambda *a:m)
    def reached():
        return B._has_robot_reached_vehicle_waypoint(backend,object(),Pose(),
            position_tolerance_m=.35,yaw_tolerance_rad=np.radians(5),speed_tolerance_mps=.02)[0]
    assert not reached()
    m['yaw_error_rad']=.01;m['linear_speed_mps']=.1
    assert not reached()
    m['linear_speed_mps']=.001
    assert reached()


def test_completed_translation_waits_for_waypoint_heading_instead_of_stopping():
    from types import SimpleNamespace
    from unittest.mock import Mock
    from geometry_msgs.msg import Pose
    from ruckig import Result
    from simlab.uvms_backend import UVMSBackendCore as B
    from simlab.robot import ControlMode
    from simlab.vehicle_waypoint_mission import VehicleWaypointMission
    mission=VehicleWaypointMission('robot_1_');mission.add_waypoint(Pose());mission.start();mission.mark_planning()
    robot=SimpleNamespace(k_robot=0,prefix='robot_1_',
        control_mode=ControlMode.PLANNER,sim_reset_hold=False,planner_action_client=SimpleNamespace(busy=False),
        vehicle_cart_traj=SimpleNamespace(active=False,last_result=Result.Finished),abrupt_planner_stop=Mock(),
        final_goal_map_ned_6=np.zeros(6),_accept_planner_results=True,
        planner=SimpleNamespace(planned_result={'is_success':True}))
    backend=SimpleNamespace(robots=[robot],vehicle_waypoint_missions={0:mission},node=Mock(),
        _has_robot_reached_vehicle_waypoint=lambda *a,**kw:(False,None))
    B.vehicle_waypoint_execution_callback(backend)
    assert mission.executing and mission.active_index==0
    robot.abrupt_planner_stop.assert_not_called()
    backend._has_robot_reached_vehicle_waypoint=lambda *a,**kw:(True,{})
    B.vehicle_waypoint_execution_callback(backend)
    assert not mission.executing


def test_waypoint_inside_tolerance_does_not_skip_unfinished_translation():
    from types import SimpleNamespace as NS
    from unittest.mock import Mock
    from geometry_msgs.msg import Pose
    from ruckig import Result
    from simlab.uvms_backend import UVMSBackendCore as B
    from simlab.robot import ControlMode
    from simlab.vehicle_waypoint_mission import VehicleWaypointMission
    mission=VehicleWaypointMission('robot_1_');mission.add_waypoint(Pose());mission.start();mission.mark_planning()
    robot=NS(k_robot=0,prefix='robot_1_',
        control_mode=ControlMode.PLANNER,sim_reset_hold=False,planner_action_client=NS(busy=False),
        vehicle_cart_traj=NS(active=True,last_result=Result.Working),stop_vehicle_plan_with_feedback_hold=Mock(),
        final_goal_map_ned_6=np.zeros(6),_accept_planner_results=True,
        planner=NS(planned_result={'is_success':True}),hold_current_state_with_feedback=Mock())
    backend=NS(robots=[robot],vehicle_waypoint_missions={0:mission},node=Mock(),
        _has_robot_reached_vehicle_waypoint=lambda *a,**kw:(True,None))
    B.vehicle_waypoint_execution_callback(backend)
    assert mission.executing and robot.vehicle_cart_traj.active
    assert mission.active_index==0
    # A stale Finished result after cancellation must not resurrect settling.
    robot.vehicle_cart_traj.active=False;robot.vehicle_cart_traj.last_result=Result.Finished
    robot.final_goal_map_ned_6=None;robot._accept_planner_results=False;robot.planner.planned_result=None
    backend._has_robot_reached_vehicle_waypoint=lambda *a,**kw:(False,None)
    B.vehicle_waypoint_execution_callback(backend)
    assert not mission.executing
    robot.stop_vehicle_plan_with_feedback_hold.assert_called_once()


def test_waypoint_metrics_require_valid_velocity_and_orientation():
    from types import SimpleNamespace as NS
    from geometry_msgs.msg import Pose
    from simlab.uvms_backend import UVMSBackendCore as B
    actual=Pose();actual.orientation.w=1.;goal=Pose();goal.orientation.w=1.
    state={}
    robot=NS(_pose_from_state_in_frame=lambda _:actual,get_state=lambda:state,
             vehicle_cart_traj=None,vehicle_path_yaw_mode='goal')
    backend=NS(world_frame='world')
    assert B._robot_waypoint_tracking_metrics(backend,robot,goal) is None
    state['ned_vel']=[float('nan')]*6
    assert B._robot_waypoint_tracking_metrics(backend,robot,goal) is None
    state['ned_vel']=[0.]*6
    assert B._robot_waypoint_tracking_metrics(backend,robot,goal)['yaw_error_rad']==0.
    goal.orientation.w=0.
    assert B._robot_waypoint_tracking_metrics(backend,robot,goal) is None


def test_pid_task_endpoint_uses_nearest_equivalent_heading():
    """Actual PID must not unwind accumulated waypoint turns for an IK endpoint."""
    import casadi as ca
    from pathlib import Path
    from simlab.controller_profiles import select_controller_defaults
    _, params = select_controller_defaults('robot_1_')
    pid = ca.Function.load(str(Path(__file__).parents[1] /
        'resource/model_functions/vehicle/uv_reg_pid_controller.casadi'))
    robot = Robot.__new__(Robot)
    for turns in (-3, -1, 1, 3):
        state = np.zeros(12)
        state[5] = turns * 2*np.pi + .2
        target = np.zeros(6)
        target[5] = robot.normalize_angle(.3, state[5])
        output = pid(params.model_params, np.ones(6), np.zeros(6), np.zeros(6),
                     np.zeros(6), state, target, np.zeros(6), .01,
                     params.i_limit, params.u_min, params.u_max)
        np.testing.assert_allclose(float(output[0][5]), .1, atol=1e-12)
