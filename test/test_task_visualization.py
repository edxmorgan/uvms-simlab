from types import SimpleNamespace
from unittest.mock import Mock
from simlab.robot import Robot,ControlMode


def test_task_mode_draws_task_plan_without_reading_active_old_trajectory():
    planner=Mock(task_plan={});trajectory=Mock(active=True)
    robot=SimpleNamespace(planner=planner,vehicle_cart_traj=trajectory,
        node=Mock(),world_frame='world',sim_reset_hold=False,
        task_based_controller=True,control_mode=ControlMode.PLANNER,
        _metric_recording_inputs=({}, {}), reference_markers=Mock())
    Robot._publish_reference_markers(robot)
    robot.reference_markers.clear.assert_called_once()
    trajectory.current_reference.assert_not_called()
    robot.reference_markers.publish.assert_not_called()
    Robot.planner_viz_callback(robot)
    planner.update_task_plan_viz.assert_called_once()
    planner.clear_path.assert_not_called()
    planner.update_path_viz.assert_not_called()


def test_cached_workspace_clouds_clear_and_restore_on_mode_switch():
    from simlab.uvms_backend import UVMSBackendCore
    from sensor_msgs.msg import PointCloud2
    clouds = (PointCloud2(width=10), PointCloud2(width=20), PointCloud2(width=0))
    backend = SimpleNamespace(_target_cloud_messages=clouds,
        selected_robot=SimpleNamespace(task_based_controller=False),
        taskspace_pc_publisher_=Mock(), rov_pc_publisher_=Mock())
    for publisher in (backend.taskspace_pc_publisher_, backend.rov_pc_publisher_):
        publisher.get_subscription_count.return_value = 1
    UVMSBackendCore.vehicle_target_cloud_timer_callback(backend)
    assert backend.taskspace_pc_publisher_.publish.call_args.args[0] is clouds[0]
    assert backend.rov_pc_publisher_.publish.call_args.args[0] is clouds[1]
    backend.selected_robot.task_based_controller = True
    UVMSBackendCore.vehicle_target_cloud_timer_callback(backend)
    assert backend.taskspace_pc_publisher_.publish.call_args.args[0] is clouds[2]
    assert backend.rov_pc_publisher_.publish.call_args.args[0] is clouds[2]
    backend.selected_robot.task_based_controller = False
    UVMSBackendCore.vehicle_target_cloud_timer_callback(backend)
    assert backend.taskspace_pc_publisher_.publish.call_args.args[0] is clouds[0]


def test_scene_transition_clears_clouds_until_reset_target_is_committed():
    from simlab.uvms_backend import UVMSBackendCore
    from sensor_msgs.msg import PointCloud2
    clouds = (PointCloud2(width=10), PointCloud2(width=20), PointCloud2(width=0))
    backend = SimpleNamespace(_target_cloud_messages=clouds, scene_transition=True,
        selected_robot=SimpleNamespace(task_based_controller=False),
        taskspace_pc_publisher_=Mock(), rov_pc_publisher_=Mock())
    for publisher in (backend.taskspace_pc_publisher_, backend.rov_pc_publisher_):
        publisher.get_subscription_count.return_value = 1
    UVMSBackendCore.vehicle_target_cloud_timer_callback(backend)
    assert backend.taskspace_pc_publisher_.publish.call_args.args[0] is clouds[2]
    assert backend.rov_pc_publisher_.publish.call_args.args[0] is clouds[2]
    backend.scene_transition = False
    UVMSBackendCore.vehicle_target_cloud_timer_callback(backend)
    assert backend.taskspace_pc_publisher_.publish.call_args.args[0] is clouds[0]
    assert backend.rov_pc_publisher_.publish.call_args.args[0] is clouds[1]


def test_target_cloud_republication_preserves_geometry_and_latest_tf_stamp():
    import numpy as np
    from std_msgs.msg import Header
    from sensor_msgs_py.point_cloud2 import create_cloud_xyz32
    from copy import deepcopy
    from simlab.uvms_backend import UVMSBackendCore

    header=Header(frame_id='vehicle_marker_frame')
    clouds=tuple(create_cloud_xyz32(header, points) for points in (
        np.array([[.1,.2,.3],[-.1,-.2,-.3]],dtype=np.float32),
        np.array([[.3,0.,0.]],dtype=np.float32), np.empty((0,3),dtype=np.float32)))
    snapshots=tuple(deepcopy(cloud) for cloud in clouds)
    geometry_bytes=tuple(bytes(cloud.data) for cloud in clouds)
    backend=SimpleNamespace(_target_cloud_messages=clouds,
        selected_robot=SimpleNamespace(task_based_controller=False),
        taskspace_pc_publisher_=Mock(),rov_pc_publisher_=Mock())
    for publisher in (backend.taskspace_pc_publisher_,backend.rov_pc_publisher_):
        publisher.get_subscription_count.return_value=1
    # A mode transition, a new subscriber and robot selection all reuse the
    # same target-frame geometry; none regenerates random ellipsoid points.
    for robot in (SimpleNamespace(task_based_controller=False),
                  SimpleNamespace(task_based_controller=True),
                  SimpleNamespace(task_based_controller=False)):
        backend.selected_robot=robot
        UVMSBackendCore.vehicle_target_cloud_timer_callback(backend)
    # CDR alignment padding is unspecified and can vary across serialization
    # calls. Compare the semantic message and its actual point payload instead.
    assert clouds==snapshots
    assert tuple(bytes(cloud.data) for cloud in clouds)==geometry_bytes
    for publisher,visible in ((backend.taskspace_pc_publisher_,clouds[0]),
                              (backend.rov_pc_publisher_,clouds[1])):
        assert [call.args[0] for call in publisher.publish.call_args_list]==[visible,clouds[2],visible]
        publisher.publish.reset_mock()
        publisher.get_subscription_count.return_value=0
    UVMSBackendCore.vehicle_target_cloud_timer_callback(backend)
    backend.taskspace_pc_publisher_.publish.assert_not_called()
    backend.rov_pc_publisher_.publish.assert_not_called()
    assert all(cloud.header.frame_id=='vehicle_marker_frame' for cloud in clouds)
    assert all(cloud.header.stamp.sec==cloud.header.stamp.nanosec==0 for cloud in clouds)


def test_stationary_target_tf_republication_changes_only_observation_stamp():
    from builtin_interfaces.msg import Time
    from geometry_msgs.msg import Pose
    from simlab.uvms_backend import UVMSBackendCore
    target=Pose()
    target.position.x=1.25
    target.position.y=-.4
    target.position.z=-2.
    target.orientation.w=1.
    clock=Mock()
    clock.now.return_value.to_msg.side_effect=[Time(sec=1),Time(sec=2)]
    backend=SimpleNamespace(node=Mock(get_clock=Mock(return_value=clock)),
        target_vehicle_pose=target,world_frame='world',
        vehicle_target_frame='vehicle_marker_frame',tf_broadcaster=Mock())
    UVMSBackendCore.target_vehicle_in_world_tf_timer_callback(backend)
    UVMSBackendCore.target_vehicle_in_world_tf_timer_callback(backend)
    first,second=[call.args[0] for call in backend.tf_broadcaster.sendTransform.call_args_list]
    assert first.header.frame_id==second.header.frame_id=='world'
    assert first.child_frame_id==second.child_frame_id=='vehicle_marker_frame'
    assert first.transform==second.transform
    assert first.header.stamp.sec==1 and second.header.stamp.sec==2
    assert first.transform.translation.x==target.position.x


def test_timed_task_plan_draws_vehicle_and_tool_curves_from_accepted_samples():
    import numpy as np
    from builtin_interfaces.msg import Time
    from visualization_msgs.msg import Marker
    from simlab.planner_markers import PathPlanner
    publisher = Mock()
    planner = PathPlanner(publisher, ns='robot_1/planner')
    vehicle = np.array([[0., 0., -1.], [.2, .1, -1.1], [.4, 0., -1.2]])
    tool = vehicle + [0., 0., -.5]
    expected_vehicle, expected_tool = vehicle.copy(), tool.copy()
    planner.set_task_plan(vehicle, tool, timed=True)
    vehicle[:] = 99.
    tool[:] = 99.
    planner.update_task_plan_viz(Time(sec=1), 'world')
    markers = [call.args[0] for call in publisher.publish.call_args_list]
    curves = {marker.ns: marker for marker in markers if marker.type == Marker.LINE_STRIP}
    assert set(curves) == {'robot_1/planner', 'robot_1/planner/tool'}
    for namespace, expected in [('robot_1/planner', expected_vehicle),
                                ('robot_1/planner/tool', expected_tool)]:
        marker = curves[namespace]
        assert marker.action == Marker.ADD and marker.header.frame_id == 'world'
        np.testing.assert_allclose([[p.x, p.y, p.z] for p in marker.points], expected)
    assert curves['robot_1/planner'].color.b > curves['robot_1/planner'].color.r
    assert curves['robot_1/planner/tool'].color.r > curves['robot_1/planner/tool'].color.b
    endpoints = [marker for marker in markers if marker.type == Marker.SPHERE]
    assert len(endpoints) == 2
    for marker in endpoints:
        expected = expected_tool[-1] if marker.ns.endswith('/tool') else expected_vehicle[-1]
        np.testing.assert_allclose([marker.pose.position.x, marker.pose.position.y,
                                    marker.pose.position.z], expected)


def test_endpoint_ik_shows_endpoints_and_clears_previous_timed_layers():
    from builtin_interfaces.msg import Time
    from visualization_msgs.msg import Marker
    from simlab.planner_markers import PathPlanner
    publisher = Mock()
    planner = PathPlanner(publisher)
    planner.set_task_plan([[0., 0., -1.], [1., 0., -1.]],
                          [[0., 0., -1.5], [1., 0., -1.5]], timed=True)
    planner.update_task_plan_viz(Time(sec=1), 'world')
    publisher.reset_mock()
    planner.set_task_plan([[2., 0., -1.]], [[2., 0., -1.5]], timed=False)
    planner.update_task_plan_viz(Time(sec=2), 'world')
    markers = [call.args[0] for call in publisher.publish.call_args_list]
    added = [marker for marker in markers if marker.action == Marker.ADD]
    assert len(added) == 2 and all(marker.type == Marker.SPHERE for marker in added)
    deleted = {(marker.ns, marker.id) for marker in markers if marker.action == Marker.DELETE}
    assert {(planner.ns, planner.base_id), (planner.ns+'/tool', planner.base_id)} <= deleted
    publisher.reset_mock()
    planner.clear_path(Time(sec=3), 'world')
    markers = [call.args[0] for call in publisher.publish.call_args_list]
    assert planner.task_plan is None
    assert all(marker.action == Marker.DELETE for marker in markers)
    deleted = {(marker.ns, marker.id) for marker in markers}
    assert {(namespace, marker_id) for namespace in (planner.ns, planner.ns+'/tool')
            for marker_id in (planner.base_id, planner.base_id+1)} <= deleted


def test_motion_reference_follows_velocity_in_reverse_and_becomes_a_point_at_rest():
    import numpy as np
    from builtin_interfaces.msg import Time
    from scipy.spatial.transform import Rotation
    from visualization_msgs.msg import Marker
    from simlab.planner_markers import ReferenceMarkerPublisher
    pub = Mock()
    node = Mock()
    node.create_publisher.return_value = pub
    stream = ReferenceMarkerPublisher(node, 'robot_1_')
    for i, velocity in enumerate(([-.1, .04, -.02], [0., 0., 0.], [-.1, .04, -.02])):
        stream.publish(Time(sec=1, nanosec=i*1_000_000), vehicle=dict(
            frame_id='map', xyz=[1., 2., 3.], velocity=velocity, size=.08))
        marker = pub.publish.call_args.args[0].markers[0]
        if i == 1:
            assert marker.type == Marker.SPHERE
        else:
            assert marker.type == Marker.ARROW
            q = marker.pose.orientation
            actual = Rotation.from_quat([q.x, q.y, q.z, q.w]).apply([1., 0., 0.])
            np.testing.assert_allclose(actual, np.array(velocity)/np.linalg.norm(velocity))
    assert pub.publish.call_count == 3


def test_idle_markers_clear_once_and_unchanged_paths_reuse_points():
    from builtin_interfaces.msg import Time
    from simlab.planner_markers import PathPlanner
    publisher = Mock()
    planner = PathPlanner(publisher)
    for _ in range(20):
        planner.clear_path(Time(), 'world')
    assert publisher.publish.call_count == 4
    planner.set_task_plan([[0., 0., -1.], [1., 0., -1.]],
                          [[0., 0., -1.5], [1., 0., -1.5]], timed=True)
    planner.update_task_plan_viz(Time(sec=1), 'world')
    first_points = planner._last_points
    tool_points = planner.tool_layer._last_points
    planner.update_task_plan_viz(Time(sec=2), 'world')
    assert planner._last_points is first_points
    assert planner.tool_layer._last_points is tool_points
    publisher.reset_mock()
    planner.clear_path(Time(sec=3), 'world')
    count = publisher.publish.call_count
    planner.clear_path(Time(sec=4), 'world')
    assert publisher.publish.call_count == count


def test_startup_cleanup_removes_owned_tool_paths_without_creating_layers():
    from builtin_interfaces.msg import Time
    from visualization_msgs.msg import Marker
    from simlab.planner_markers import PathPlanner
    publisher = Mock()
    planner = PathPlanner(publisher, ns='planner/robot_1_', base_id=0)
    stale = {(namespace, marker_id) for namespace in ('planner/robot_1_/tool',
             'planner/robot_2_/tool') for marker_id in (0, 1)}
    planner.clear_path(Time(sec=1), 'world')
    first_messages = [call.args[0] for call in publisher.publish.call_args_list]
    for marker in first_messages:
        assert marker.action == Marker.DELETE
        stale.discard((marker.ns, marker.id))
    assert stale == {('planner/robot_2_/tool', marker_id) for marker_id in (0, 1)}
    assert planner.tool_layer is None
    assert {marker.ns for marker in first_messages} == {'planner/robot_1_', 'planner/robot_1_/tool'}
    planner.clear_path(Time(sec=2), 'world')
    assert publisher.publish.call_count == len(first_messages)
    publisher.reset_mock()
    leaf = PathPlanner(publisher, ns='planner/robot_1_/tool', owns_tool_layer=False)
    leaf.clear_path(Time(sec=1), 'world')
    assert all(call.args[0].ns == leaf.ns for call in publisher.publish.call_args_list)


def test_command_publication_updates_task_arrows_immediately_without_sampling_or_fk():
    import numpy as np
    from builtin_interfaces.msg import Time
    from visualization_msgs.msg import Marker
    from simlab.planner_markers import PathPlanner, ReferenceMarkerPublisher
    from simlab.motion_planning.trajectory_generators.whole_body import WholeBodyTrajectory
    from simlab.reference_runtime import IssuedReference
    publisher = Mock()
    planner = PathPlanner(publisher)
    planner.set_task_plan([[0., 0., -1.]], [[0., 0., -1.5]], timed=True)
    sampler = WholeBodyTrajectory([[0., 0., -1., 1., 0., 0., 0., 0.],
                                   [-.1, 0., -1., 1., 0., 0., 0., .1]], [1.])
    reference = sampler.sample(.2)
    sample_stamp = Time(sec=1, nanosec=200_000_000)
    node = Mock()
    node.get_clock().now().to_msg.return_value = Time(sec=1, nanosec=210_000_000)
    reference_publisher = Mock()
    node.create_publisher.return_value = reference_publisher
    reference_markers = ReferenceMarkerPublisher(node, 'robot_1_')
    tool = np.array([.7, -.4, -1.5, .1, .2, .3])
    robot = SimpleNamespace(prefix='robot_1_', planner=planner, vehicle_cart_traj=Mock(), node=node,
        world_frame='world', map_frame='robot_1_map', sim_reset_hold=False, task_based_controller=True,
        control_mode=ControlMode.PLANNER,
        _whole_body_motion={'reference': reference, 'sample_stamp': sample_stamp},
        reference_markers=reference_markers,
        vehicle_effort_command_publisher=Mock(), manipulator_effort_command_publisher=Mock(),
        fk_eval=Mock(side_effect=AssertionError('display must reuse the existing FK result')))
    def issued(ref, stamp):
        return IssuedReference.capture(state={}, active=True,
            reference_stamp_ns=stamp.sec*1_000_000_000+stamp.nanosec,
            reference={'world_pose': ref.vehicle_pose, 'body_vel': ref.body_velocity,
                       'tool_pose': tool.copy(), 'tool_velocity': [.03, -.02, .01]})
    robot._pending_issued_reference = issued(reference, sample_stamp)
    Robot.publish_vehicle_and_arm(robot, [0.]*6, [0.]*5)
    assert reference_publisher.publish.call_count == 1
    arrows = reference_publisher.publish.call_args.args[0].markers
    publisher.publish.assert_not_called()
    assert len(arrows) == 2
    assert all(marker.header.stamp == sample_stamp for marker in arrows)
    assert arrows[0].header.frame_id == 'world'
    assert arrows[1].header.frame_id == 'robot_1_map'
    from scipy.spatial.transform import Rotation
    for marker, velocity in zip(arrows, ([-1., 0., 0.], [.03, -.02, .01])):
        q = marker.pose.orientation
        forward = Rotation.from_quat([q.x, q.y, q.z, q.w]).apply([1., 0., 0.])
        np.testing.assert_allclose(forward, np.array(velocity)/np.linalg.norm(velocity), atol=1e-12)
    np.testing.assert_allclose([arrows[0].pose.position.x, arrows[0].pose.position.y,
                               arrows[0].pose.position.z], reference.vehicle_pose[:3])
    np.testing.assert_allclose([arrows[1].pose.position.x, arrows[1].pose.position.y,
                               arrows[1].pose.position.z], tool[:3])
    # Another control sample inside the old display interval is visible immediately.
    robot._whole_body_motion['reference'] = sampler.sample(.206666667)
    robot._whole_body_motion['sample_stamp'] = Time(sec=1, nanosec=206_666_667)
    tool[0] += .001
    robot._pending_issued_reference = issued(robot._whole_body_motion['reference'],
                                           robot._whole_body_motion['sample_stamp'])
    Robot.publish_vehicle_and_arm(robot, [0.]*6, [0.]*5)
    assert reference_publisher.publish.call_count == 2
    assert all(m.header.stamp == Time(sec=1, nanosec=206_666_667)
               for m in reference_publisher.publish.call_args.args[0].markers)
    robot.fk_eval.assert_not_called()
    robot.vehicle_cart_traj.current_reference.assert_not_called()
    robot.arm = SimpleNamespace(q_command=[0.]*4)
    Robot._clear_task_reference_derivatives(robot)
    Robot.publish_vehicle_and_arm(robot, [0.]*6, [0.]*5)
    assert reference_publisher.publish.call_count == 3
    assert all(m.action == Marker.DELETE for m in reference_publisher.publish.call_args.args[0].markers)
    assert robot._whole_body_motion is None


def test_task_mode_without_accepted_plan_clears_old_vehicle_path():
    planner = Mock(task_plan=None)
    robot = SimpleNamespace(planner=planner, node=Mock(), world_frame='world',
                            sim_reset_hold=False, task_based_controller=True,
                            control_mode=ControlMode.PLANNER)
    Robot.planner_viz_callback(robot)
    planner.clear_path.assert_called_once()
    planner.update_task_plan_viz.assert_not_called()
    planner.update_path_viz.assert_not_called()


def test_joint_arrow_uses_issued_map_command_without_resampling_the_generator():
    import numpy as np
    from builtin_interfaces.msg import Time
    from geometry_msgs.msg import TransformStamped
    from scipy.spatial.transform import Rotation
    from tf2_geometry_msgs import do_transform_pose
    from simlab.planner_markers import PathPlanner, ReferenceMarkerPublisher
    from simlab.reference_runtime import IssuedReference
    publisher = Mock()
    planner = PathPlanner(publisher)
    node = Mock()
    node.get_clock().now().to_msg.return_value = Time(sec=5)
    reference_publisher = Mock()
    node.create_publisher.return_value = reference_publisher
    trajectory = Mock(active=True)
    trajectory.current_reference.side_effect = AssertionError('must not resample for display')
    reference = {'pose': [4., 2., 1., .1, .2, .3],
                 'trajectory_direction': [.02, -.03, .01]}
    robot = SimpleNamespace(planner=planner, vehicle_cart_traj=trajectory, node=node,
        world_frame='world', map_frame='robot_1_map', sim_reset_hold=False,
        task_based_controller=False, control_mode=ControlMode.PLANNER,
        reference_markers=ReferenceMarkerPublisher(node, 'robot_1_'),
        _issued_reference=IssuedReference.capture(state={}, reference=reference,
            active=True, reference_stamp_ns=5_000_000_000))
    Robot._publish_reference_markers(robot)
    marker, tool = reference_publisher.publish.call_args.args[0].markers
    from visualization_msgs.msg import Marker
    assert tool.action == Marker.DELETE
    publisher.publish.assert_not_called()
    assert marker.header.frame_id == 'robot_1_map'
    transform = TransformStamped()
    transform.header.frame_id, transform.child_frame_id = 'world', 'robot_1_map'
    transform.transform.translation.x, transform.transform.translation.y = 1.3, -.4
    rotation = Rotation.from_euler('z', 1.1)
    q = transform.transform.rotation
    q.x, q.y, q.z, q.w = rotation.as_quat()
    world = do_transform_pose(marker.pose, transform)
    np.testing.assert_allclose([world.position.x, world.position.y, world.position.z],
        rotation.apply([4., -2., -1.]) + [1.3, -.4, 0.])
    q = marker.pose.orientation
    direction = Rotation.from_quat([q.x, q.y, q.z, q.w]).apply([1., 0., 0.])
    np.testing.assert_allclose(direction, np.array([.02, .03, -.01])/np.linalg.norm([.02, .03, -.01]))
    trajectory.current_reference.assert_not_called()


def test_task_path_uses_timed_sampler_and_fk_at_geometric_vertices():
    import numpy as np
    from scipy.spatial.transform import Rotation
    from simlab.planner_markers import task_path_samples
    from simlab.motion_planning.trajectory_generators.whole_body import WholeBodyTrajectory
    configurations = np.array([[0., 0., -1., 1., 0., 0., 0., 0.],
                               [.4, .2, -1., np.sqrt(.5), 0., 0., np.sqrt(.5), .5],
                               [.8, 0., -1., 0., 0., 0., 1., 1.]])
    sampler = WholeBodyTrajectory(configurations, [.37, .41])
    before = sampler.configurations.copy()
    mounting, tip = object(), object()

    def fk(joints, received_mounting, vehicle_xyz_rpy, received_tip):
        assert received_mounting is mounting and received_tip is tip
        rotation = Rotation.from_euler('xyz', vehicle_xyz_rpy[3:])
        tool_xyz = vehicle_xyz_rpy[:3] + rotation.apply([joints[0], 0., -.5])
        return [np.r_[tool_xyz, rotation.as_quat()[[3, 0, 1, 2]]]]

    vehicle, tool = task_path_samples(sampler, fk, mounting, tip)
    np.testing.assert_allclose(vehicle[0], configurations[0, :3])
    np.testing.assert_allclose(vehicle[-1], configurations[-1, :3], atol=1e-12)
    np.testing.assert_allclose(tool[0], [0., 0., -1.5])
    np.testing.assert_allclose(tool[-1], [-.2, 0., -1.5], atol=1e-12)
    vertex = np.flatnonzero(np.all(np.isclose(vehicle, configurations[1, :3]), axis=1))
    assert len(vertex) == 1
    np.testing.assert_allclose(tool[vertex[0]], [.4, .7, -1.5], atol=1e-12)
    np.testing.assert_array_equal(sampler.configurations, before)
