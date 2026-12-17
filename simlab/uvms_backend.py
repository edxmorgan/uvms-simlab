# Copyright (C) 2025 Edward Morgan
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or (at your
# option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program. If not, see <https://www.gnu.org/licenses/>.

#!/usr/bin/env python3
import copy
import threading
from contextlib import ExitStack, contextmanager
import json
import textwrap
from datetime import datetime
from simlab.controller_profiles import ARM_DEFAULTS, arm_model_configuration
from rclpy.node import Node
from rclpy.parameter import Parameter as NodeParameter
from rclpy.time import Time
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import SetParameters
import rclpy
from simlab.fcl_checker import FCLWorld
from simlab.planner_world import PlannerWorld, DEFAULT_BOUNDARY_TRACKING_TOLERANCE_M
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull
import os
import ament_index_python
from simlab.utils import geometry
from simlab.utils.frames import PoseX
from rclpy.qos import QoSProfile, QoSHistoryPolicy, QoSDurabilityPolicy, QoSReliabilityPolicy
from visualization_msgs.msg import Marker
import tf2_ros
from typing import Dict, TypeVar, cast
from simlab.robot import Robot, ControlMode, ControlSpace, yaw_only_quat_wxyz, control_state_qos
from ruckig import Result as TrajectoryResult
from geometry_msgs.msg import Pose
from std_msgs.msg import Header, String
import sensor_msgs_py.point_cloud2 as pc2
from sensor_msgs.msg import PointCloud2
from geometry_msgs.msg import PoseStamped
from control_msgs.msg import DynamicJointState
from rviz_2d_overlay_msgs.msg import OverlayText
from simlab.srv import (
    BackendPoseCommand,
    BackendRobotCommand,
    BackendWorldCommand,
    BackendWaypointCommand,
)
from ros2_control_blue_reach_5.msg import DynamicObstacleArray
from ros2_control_blue_reach_5.srv import ResetSimUvms
from simlab.planner_markers import PathPlanner, ReferenceMarkerPublisher
from simlab.motion_planning.trajectory_generators import vehicle_trajectory_generator_class
from simlab.motion_planning.dynamic_replanners import dynamic_replanner_class
from simlab.dynamic_world import DynamicWorldModel
from simlab.vehicle_waypoint_mission import (
    VehicleWaypointMission,
    VehicleWaypointViz,
    pose_position_distance,
)
from simlab.world_profiles import (
    dynamic_obstacles_from_world_profile,
    list_world_profiles,
    load_world_profile,
)


ParameterValueT = TypeVar('ParameterValueT')


def parameter_or_default(node: Node, name: str, default: ParameterValueT) -> ParameterValueT:
    parameter = node.get_parameter_or(name, NodeParameter(name, value=default))
    return cast(ParameterValueT, parameter.value)


class UVMSBackendCore:
    @property
    def selected_robot(self) -> Robot:
        robot = self.robot_selected
        if robot is None:
            raise RuntimeError('No robot is selected')
        return robot

    @staticmethod
    def _new_robot_targets():
        targets = [Pose(), Pose(), Pose()]
        for pose in targets:
            pose.orientation.w = 1.0
        return targets

    def _targets_for_robot(self, robot=None):
        robot = self.robot_selected if robot is None else robot
        key = None if robot is None else robot.k_robot
        if key not in self._robot_targets:
            self._robot_targets[key] = self._new_robot_targets()
        return self._robot_targets[key]

    def get_robot_targets(self, robot):
        """Return a read-only snapshot; the backend owns each robot's targets."""
        with self._target_state_lock:
            targets = self._robot_targets.get(robot.k_robot)
            if targets is None:
                targets = self._new_robot_targets()
            return tuple(copy.deepcopy(pose) for pose in targets)

    @property
    def _target_state_lock(self):
        lock = self.__dict__.get('_target_state_mutex')
        if lock is None:
            lock = self._target_state_mutex = threading.RLock()
        return lock

    def _mark_task_target_changed(self, robot):
        versions = self.__dict__.setdefault('_task_target_versions', {})
        versions[robot.k_robot] = object()

    def task_target_revision(self, robot):
        with self._target_state_lock:
            return self.__dict__.setdefault('_task_target_versions', {}).setdefault(robot.k_robot, object())

    def task_target_is_current(self, robot, revision):
        return self.task_target_revision(robot) is revision

    def capture_task_target(self, robot):
        """Atomically snapshot the user target and its generation."""
        with self._target_state_lock:
            return copy.deepcopy(self._targets_for_robot(robot)[2]), self.task_target_revision(robot)

    @contextmanager
    def admit_task_target(self, robot, revision):
        """Commit a prepared plan atomically against target edits."""
        with self._target_state_lock:
            if not self.task_target_is_current(robot, revision):
                raise ValueError('Task target changed before trajectory admission')
            yield

    @property
    def target_vehicle_pose(self):
        return self._targets_for_robot()[0]

    @target_vehicle_pose.setter
    def target_vehicle_pose(self, pose):
        self._targets_for_robot()[0] = pose

    @property
    def target_arm_base_endeffector_pose(self):
        return self._targets_for_robot()[1]

    @target_arm_base_endeffector_pose.setter
    def target_arm_base_endeffector_pose(self, pose):
        self._targets_for_robot()[1] = pose

    @property
    def target_world_endeffector_pose(self):
        with self._target_state_lock:
            return copy.deepcopy(self._targets_for_robot()[2])

    @target_world_endeffector_pose.setter
    def target_world_endeffector_pose(self, pose):
        selected = getattr(self, 'robot_selected', None)
        with self._target_state_lock:
            self._targets_for_robot()[2] = copy.deepcopy(pose)
            if selected is not None:
                self._mark_task_target_changed(selected)

    def _notify_state_changed(self, robot=None):
        callback = getattr(self, 'on_targets_reset', None)
        if callback is not None and (robot is None or robot is self.robot_selected):
            callback()

    @staticmethod
    def _validated_pose(pose):
        result = copy.deepcopy(pose)
        p, q = result.position, result.orientation
        values = np.array([p.x, p.y, p.z, q.x, q.y, q.z, q.w], dtype=float)
        scale = np.max(np.abs(values[3:]))
        if not np.isfinite(values).all() or scale == 0.:
            raise ValueError('pose requires finite coordinates and a nonzero quaternion')
        quaternion = values[3:] / scale
        q.x, q.y, q.z, q.w = quaternion / np.linalg.norm(quaternion)
        return result

    def _world_arm_target(self, vehicle, arm):
        mount = self.arm_base_wrt_vehicle_center_Pose
        def rotation(pose):
            q = pose.orientation
            return Rotation.from_quat([q.x, q.y, q.z, q.w])
        rv, rm, ra = rotation(vehicle), rotation(mount), rotation(arm)
        xyz = np.array([vehicle.position.x, vehicle.position.y, vehicle.position.z]) + rv.apply(
            np.array([mount.position.x, mount.position.y, mount.position.z]) + rm.apply(
                [arm.position.x, arm.position.y, arm.position.z]))
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = xyz
        pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = (rv * rm * ra).as_quat()
        return pose

    def __init__(self, node: Node,
                  urdf_string: str,
                  arm_base_wrt_vehicle_center_Pose: Pose, 
                  vehicle_target_frame: str, 
                  arm_base_target_frame: str, 
                  world_frame: str, 
                  world_target_endeffector_frame: str, 
                  robot_model):
        # Non-ROS owners must exist before any acquisition can fail. Plain ROS
        # entities belong to the enclosing Node and are destroyed by that owner.
        self.node = node
        self._closed = False
        self.robots = []
        self.robot_selected = None
        self.dynamic_world = None
        self.dynamic_replanners = {}
        self.dynamic_replanner_timer = None
        self.dynamic_replanning_enabled = False
        self.motion_execution_server = None
        self._task_target_versions = {}
        self._target_state_mutex = threading.RLock()
        try:
            self._initialize(node, urdf_string, arm_base_wrt_vehicle_center_Pose,
                vehicle_target_frame, arm_base_target_frame, world_frame,
                world_target_endeffector_frame, robot_model)
        except BaseException as error:
            try:
                self.close()
            except BaseException as cleanup_error:
                error.add_note(f'Backend initialization cleanup failed: {cleanup_error}')
            raise

    def _initialize(self, node, urdf_string, arm_base_wrt_vehicle_center_Pose,
                    vehicle_target_frame, arm_base_target_frame, world_frame,
                    world_target_endeffector_frame, robot_model):
        package_share_directory = ament_index_python.get_package_share_directory('simlab')
        self.on_targets_reset = None
        self.tf_broadcaster = tf2_ros.TransformBroadcaster(self.node)
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self.node)
        self.camera_parameters_client = self.node.create_client(
            SetParameters,
            "/gstreamer_camera_node/set_parameters",
        )
        self.sim_camera_parameters_client = self.node.create_client(
            SetParameters,
            "/sim_camera_renderer_node/set_parameters",
        )
        from simlab.srv import EditDynamicObstacles
        self.obstacle_edit_client = self.node.create_client(
            EditDynamicObstacles, '/dynamic_obstacle_sim_node/edit_dynamic_obstacles')
        self.mcap_recording_active = False
        from simlab.recording_coordinator import RecordingCoordinator
        self.recording = RecordingCoordinator(self.node, on_change=self._recording_state_changed)
        self._pending_camera_robot: Robot | None = None
        self.use_vehicle_hardware = parameter_or_default(self.node, "use_vehicle_hardware", False)
        self.camera_source = parameter_or_default(self.node, "camera_source", "auto")
        self.urdf_string = urdf_string
        self.vehicle_target_frame = vehicle_target_frame
        self.world_frame = world_frame
        self.arm_base_target_frame = arm_base_target_frame
        self.arm_base_wrt_vehicle_center_Pose = arm_base_wrt_vehicle_center_Pose
        self.world_endeffector_target_frame = world_target_endeffector_frame
        self.robot_model = robot_model
        self.fcl_world = FCLWorld(urdf_string=urdf_string, world_frame=self.world_frame, vehicle_radius=0.4)
        self.node.get_logger().info(f"self.fcl_world.floor_depth: {self.fcl_world.floor_depth:.3f} m")
        self.node.get_logger().info(f"Minimum coordinates (min_x, min_y, min_z): {self.fcl_world.min_coords}")
        self.node.get_logger().info(f"Maximum coordinates (max_x, max_y, max_z): {self.fcl_world.max_coords}")

        # Geometry and workspace metadata share the source-generated model.
        workspace_pts_path = os.path.join(package_share_directory, 'model_functions/arm/workspace.npy')
        self.workspace_pts = np.load(workspace_pts_path)
        workspace_model = arm_model_configuration()
        self.workspace_hull = ConvexHull(self.workspace_pts)
        self.workspace_tolerance_m = float(workspace_model['tolerance_m'])

        # ROV ellipsoid point cloud and hull
        self.rov_ellipsoid_cl_pts = geometry.generate_rov_ellipsoid(a=0.3, b=0.3, c=0.2, num_points=10000)
        self.vehicle_body_hull = ConvexHull(self.rov_ellipsoid_cl_pts)

        pointcloud_qos = QoSProfile(history=QoSHistoryPolicy.KEEP_LAST, depth=1, durability=QoSDurabilityPolicy.VOLATILE,
                                    reliability=QoSReliabilityPolicy.BEST_EFFORT,
        )

        self.taskspace_pc_publisher_ = self.node.create_publisher(PointCloud2,'workspace_pointcloud',pointcloud_qos)
        self.rov_pc_publisher_ = self.node.create_publisher(PointCloud2, 'base_pointcloud', pointcloud_qos)
        header = Header(frame_id=self.vehicle_target_frame, stamp=Time().to_msg())
        self._target_cloud_messages = tuple(pc2.create_cloud_xyz32(header, points) for points in (
            self.workspace_pts, self.rov_ellipsoid_cl_pts, np.empty((0, 3), dtype=np.float32)))
        self.robot_metrics_overlay_pub = self.node.create_publisher(
            OverlayText,
            'robot_metrics_overlay_text',
            10,
        )
        self.research_overlay_pub = self.node.create_publisher(
            String,
            'chatter',
            10,
        )

        robot_collision_radius = geometry.robot_obstacle_radius()
        self.node.get_logger().info(f"Planner robot approximation sphere radius set to {robot_collision_radius:.3f} m")
        self.fcl_world.set_robot_collision_radius(robot_collision_radius)
        self.dynamic_world = DynamicWorldModel(
            self.node, world_frame=self.world_frame,
            robot_radius_provider=lambda: float(self.fcl_world.vehicle_radius))
        self.dynamic_obstacle_snapshot = DynamicObstacleArray()
        self.dynamic_obstacle_snapshot.header.frame_id = self.world_frame
        self.dynamic_obstacle_snapshot_sub = self.node.create_subscription(
            DynamicObstacleArray, '/dynamic_obstacles', self._on_dynamic_obstacle_snapshot,
            QoSProfile(depth=1, reliability=QoSReliabilityPolicy.RELIABLE,
                       durability=QoSDurabilityPolicy.TRANSIENT_LOCAL))

        viz_qos = QoSProfile(history=QoSHistoryPolicy.KEEP_LAST,depth=1,durability=QoSDurabilityPolicy.VOLATILE,
                    reliability=QoSReliabilityPolicy.RELIABLE)
        planner_viz_qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            # Shared by path, goal, target and mission markers; retain full bursts.
            depth=100,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            reliability=QoSReliabilityPolicy.RELIABLE,
        )
        # publisher for FCL environment AABB
        self.env_aabb_pub = self.node.create_publisher(Marker, "fcl_environment_aabb", viz_qos)
        self.env_bounds_timer = self.node.create_timer(1.0 / 1.0, self.publish_fcl_environment_aabb_callback)
        self.fcl_update_rate = float(parameter_or_default(self.node, "interactive_fcl_update_rate", 10.0))
        if self.fcl_update_rate > 0.0:
            self.fcl_update_timer = self.node.create_timer(1.0 / self.fcl_update_rate, self.fcl_update_callback)
        else:
            self.fcl_update_timer = None
        self.target_vehicle_marker_in_world_tf_timer = self.node.create_timer(1.0 / 20.0, self.target_vehicle_in_world_tf_timer_callback)
        self.selected_marker_view_tf_timer = self.node.create_timer(1.0 / 20.0, self.selected_marker_view_tf_timer_callback)
        self.target_arm_base_marker_tf_timer = self.node.create_timer(1.0 / 20.0, self.target_arm_base_tf_timer_callback)
        self.target_endeffector_in_world_tf_timer = self.node.create_timer(1.0 / 20.0, self.target_endeffector_in_world_tf_timer_callback)
        self.vehicle_target_cloud_timer = self.node.create_timer(1.0 / 20.0, self.vehicle_target_cloud_timer_callback)
        self.arm_target_initialization_timer = self.node.create_timer(1.0 / 20.0, self.initialize_arm_target_from_feedback)
        self.robot_metrics_overlay_timer = self.node.create_timer(1.0 / 20.0, self.publish_robot_metrics_overlay_callback)
        self.research_overlay_timer = self.node.create_timer(1.0, self.publish_research_overlay_callback)
        
        self.planner_marker_publisher = self.node.create_publisher(Marker, "planned_waypoints_marker", planner_viz_qos)
        self.vehicle_waypoint_missions: Dict[int, VehicleWaypointMission] = {}
        self.vehicle_waypoint_viz: Dict[int, VehicleWaypointViz] = {}
        self.max_cartesian_waypoints = 500
        self.vehicle_trajectory_generator_name = str(
            parameter_or_default(self.node, "vehicle_trajectory_generator", "ruckig")
        ).strip()
        vehicle_trajectory_generator_cls = vehicle_trajectory_generator_class(self.vehicle_trajectory_generator_name)
        self.node.get_logger().info(
            f"Vehicle trajectory generator: {self.vehicle_trajectory_generator_name}"
        )
        prefixes = self.node.get_parameter('robots_prefix').value
        if not isinstance(prefixes, (list, tuple)) or not prefixes or not all(isinstance(p, str) for p in prefixes):
            raise ValueError('robots_prefix must be a nonempty sequence of strings')
        self.robots_prefix = list(prefixes)
        for k, prefix in enumerate(self.robots_prefix):
            planner = PathPlanner(self.planner_marker_publisher, ns=f"planner/{prefix}", base_id=k)
            vehicle_cart_traj = vehicle_trajectory_generator_cls(
                self.node,
                dofs=3,
                control_dt=1.0 / 60.0,
                max_waypoints=self.max_cartesian_waypoints,
            )

            robot_k = Robot(
                self.node,
                self.tf_buffer,
                k,
                4,
                prefix,
                planner,
                vehicle_cart_traj,
                world_frame=self.world_frame,
                create_subscriptions=False,
            )
            # Own it immediately, before marker setup and later robots can fail.
            self.robots.append(robot_k)
            robot_k.recording_coordinator = self.recording
            robot_k.reference_markers = ReferenceMarkerPublisher(
                self.node, prefix, namespace=planner.ns, base_id=planner.base_id,
                legacy_publisher=self.planner_marker_publisher, world_frame=self.world_frame)
            robot_k.set_control_mode(ControlMode.PLANNER)
            robot_k.dynamic_obstacle_snapshot_provider = self.dynamic_obstacle_snapshot_for_recording
            robot_k.task_motion_validator = lambda start, goal, prefix=robot_k.prefix: self.validate_task_vehicle_motion(start, goal, prefix)
            robot_k.vehicle_reference_validator = (
                lambda generator, robot=robot_k: self._validate_vehicle_reference(robot, generator))
            robot_k.task_vehicle_bounds_provider = self.task_vehicle_bounds
            from simlab.whole_body_execution import scene_revision
            robot_k.planning_scene_revision = lambda: scene_revision(self)

            self.vehicle_waypoint_missions[k] = VehicleWaypointMission(robot_prefix=prefix)
            robot_k.on_control_mode_changed = self.vehicle_waypoint_missions[k].stop
            self.vehicle_waypoint_viz[k] = VehicleWaypointViz(
                self.planner_marker_publisher,
                ns=f"vehicle_waypoints/{prefix}",
                base_id=2000 + 10 * k,
            )

        self.dynamics_states_sub = self.node.create_subscription(
            DynamicJointState,
            'dynamic_joint_states',
            self._dynamic_joint_states_cb,
            control_state_qos(),
        )
        self.mocap_pose_sub = self.node.create_subscription(
            PoseStamped,
            'mocap_pose',
            self._mocap_pose_cb,
            10,
        )
        self._robot_targets = {}
        self.initialise_target_Poses()
        self.camera_selection_retry_timer = self.node.create_timer(
            0.5,
            self._retry_pending_camera_selection,
        )
        self.set_robot_selected(self.robots[0].k_robot)
        self.vehicle_waypoint_execution_timer = self.node.create_timer(
            1.0 / 10.0,
            self.vehicle_waypoint_execution_callback,
        )
        self.vehicle_waypoint_viz_timer = self.node.create_timer(
            1.0 / 2.0,
            self.vehicle_waypoint_viz_callback,
        )
        self.dynamic_replanner_name = str(
            parameter_or_default(self.node, "dynamic_replanner", "clearance_hysteresis")
        ).strip()
        self.dynamic_replanning_rate = float(parameter_or_default(self.node, "dynamic_replanning_rate", 3.0))
        self.task_boundary_tracking_tolerance = float(parameter_or_default(
            self.node, 'task_boundary_tracking_tolerance', DEFAULT_BOUNDARY_TRACKING_TOLERANCE_M))
        if not np.isfinite(self.task_boundary_tracking_tolerance) or self.task_boundary_tracking_tolerance < 0:
            raise ValueError('task_boundary_tracking_tolerance must be finite and nonnegative')
        self.dynamic_replanning_latency_budget = float(parameter_or_default(self.node, 'dynamic_replanning_latency_budget', 1.5))
        self.dynamic_replanning_cooldown = float(parameter_or_default(self.node, "dynamic_replanning_cooldown", 1.0))
        self.dynamic_replanning_lookahead_time = float(
            parameter_or_default(self.node, "dynamic_replanning_lookahead_time", 4.0)
        )
        self.dynamic_replanning_safety_margin = float(
            parameter_or_default(self.node, "dynamic_replanning_safety_margin", 0.25)
        )
        self.dynamic_replanning_hysteresis = float(
            parameter_or_default(self.node, "dynamic_replanning_hysteresis", 0.10)
        )
        self.dynamic_replanning_enabled = bool(parameter_or_default(self.node, "dynamic_replanning_enabled", False))
        self._start_dynamic_monitoring()
        self._create_backend_api_services()
        from simlab.motion_execution import MotionExecutionServer
        self.motion_execution_server = MotionExecutionServer(self)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        calibration = getattr(self, "model_calibration", None)
        if calibration is not None:
            calibration.close()
        registry = getattr(self, "model_registry", None)
        if registry is not None:
            registry.close()
        self.dynamic_replanning_enabled = False
        self.dynamic_replanners.clear()
        world, self.dynamic_world = self.dynamic_world, None
        execution, self.motion_execution_server = self.motion_execution_server, None
        timer, self.dynamic_replanner_timer = self.dynamic_replanner_timer, None
        robots, self.robots = self.robots, []
        self.robot_selected = None
        # ExitStack completes every acquired owner's cleanup, even if another
        # owner raises. Detaching first makes reentrant/repeated close harmless.
        with ExitStack() as cleanup:
            recording = getattr(self, 'recording', None)
            if recording is not None:
                cleanup.callback(recording.close)
            if world is not None:
                cleanup.callback(world.close)
            for robot in robots:
                cleanup.callback(robot.close)
            if execution is not None:
                cleanup.callback(execution.close)
            if timer is not None:
                cleanup.callback(self.node.destroy_timer, timer)
                cleanup.callback(timer.cancel)

    def dynamic_replanning_callback(self) -> None:
        for replanner in list(self.dynamic_replanners.values()):
            replanner.tick()

    def _start_dynamic_monitoring(self) -> None:
        if self.dynamic_world is None:
            self.dynamic_world = DynamicWorldModel(
                self.node,
                world_frame=self.world_frame,
                robot_radius_provider=lambda: float(self.fcl_world.vehicle_radius),
            )

        replanner_cls = dynamic_replanner_class(self.dynamic_replanner_name)
        self.dynamic_replanners = {
            robot.k_robot: replanner_cls(
                self,
                robot,
                self.vehicle_waypoint_missions[robot.k_robot],
                cooldown_s=self.dynamic_replanning_cooldown,
                lookahead_time_s=self.dynamic_replanning_lookahead_time,
                safety_margin_m=self.dynamic_replanning_safety_margin,
                replan_hysteresis_m=self.dynamic_replanning_hysteresis,
            )
            for robot in self.robots
        }
        self._recreate_dynamic_replanner_timer()

    def _enable_dynamic_replanning(self) -> None:
        self._dynamic_replanning_period(self.dynamic_replanning_rate)
        self.dynamic_replanning_enabled = True
        self._recreate_dynamic_replanner_timer()
        self.node.get_logger().info(self._dynamic_replanning_status_message())

    def _disable_dynamic_replanning(self) -> None:
        self.dynamic_replanning_enabled = False
        self._recreate_dynamic_replanner_timer()
        self.node.get_logger().info("Dynamic replanning disabled.")

    @staticmethod
    def _dynamic_replanning_period(rate):
        if not np.isfinite(rate) or rate <= 0.:
            raise ValueError('dynamic_replanning_rate must be finite and positive')
        period = 1. / rate
        if not 1e-9 <= period <= np.iinfo(np.int64).max / 1e9:
            raise ValueError('dynamic_replanning_rate is outside ROS timer resolution/range')
        return period

    def _recreate_dynamic_replanner_timer(self) -> None:
        # Validate before replacing a working timer, including launch configuration.
        if not np.isfinite(self.dynamic_replanning_rate):
            raise ValueError('dynamic_replanning_rate must be finite')
        period = (self._dynamic_replanning_period(self.dynamic_replanning_rate)
                  if self.dynamic_replanning_enabled else None)
        if self.dynamic_replanner_timer is not None:
            self.dynamic_replanner_timer.cancel()
            self.node.destroy_timer(self.dynamic_replanner_timer)
            self.dynamic_replanner_timer = None
        if period is not None:
            self.dynamic_replanner_timer = self.node.create_timer(period, self.dynamic_replanning_callback)

    def _dynamic_replanning_status_message(self) -> str:
        return (
            "Dynamic replanning "
            f"{'enabled' if self.dynamic_replanning_enabled else 'disabled'}: "
            f"strategy={self.dynamic_replanner_name}, "
            f"rate={self.dynamic_replanning_rate:.2f} Hz, "
            f"cooldown={self.dynamic_replanning_cooldown:.2f} s, "
            f"lookahead={self.dynamic_replanning_lookahead_time:.2f} s, "
            f"safety_margin={self.dynamic_replanning_safety_margin:.3f} m, "
            f"replan_hysteresis={self.dynamic_replanning_hysteresis:.3f} m, "
            + self._dynamic_replanner_status_suffix()
        )

    def _dynamic_replanner_status_suffix(self) -> str:
        if not self.dynamic_replanners:
            return ""
        summaries = "; ".join(
            replanner.status_summary()
            for _, replanner in sorted(self.dynamic_replanners.items())
        )
        return f"; {summaries}"

    def dynamic_replanning_status(self) -> tuple[bool, str]:
        return True, self._dynamic_replanning_status_message()

    def set_dynamic_replanning(
        self,
        *,
        enabled: bool | None = None,
        rate: float | None = None,
        cooldown: float | None = None,
        lookahead_time: float | None = None,
        safety_margin: float | None = None,
        replan_hysteresis: float | None = None,
    ) -> tuple[bool, str]:
        proposed = {
            'dynamic_replanning_rate': self.dynamic_replanning_rate if rate is None else float(rate),
            'dynamic_replanning_cooldown': self.dynamic_replanning_cooldown if cooldown is None else float(cooldown),
            'dynamic_replanning_lookahead_time': self.dynamic_replanning_lookahead_time if lookahead_time is None else float(lookahead_time),
            'dynamic_replanning_safety_margin': self.dynamic_replanning_safety_margin if safety_margin is None else float(safety_margin),
            'dynamic_replanning_hysteresis': self.dynamic_replanning_hysteresis if replan_hysteresis is None else float(replan_hysteresis),
        }
        try:
            self._dynamic_replanning_period(proposed['dynamic_replanning_rate'])
            for name, value in proposed.items():
                if not np.isfinite(value) or value < 0.:
                    raise ValueError(f'{name} must be finite and nonnegative')
        except ValueError as error:
            return False, str(error)
        # Commit only once every supplied/effective value has passed validation.
        for name, value in proposed.items():
            setattr(self, name, value)
        if enabled is not None:
            self.dynamic_replanning_enabled = bool(enabled)
        for replanner in self.dynamic_replanners.values():
            replanner.configure(
                cooldown_s=self.dynamic_replanning_cooldown,
                lookahead_time_s=self.dynamic_replanning_lookahead_time,
                safety_margin_m=self.dynamic_replanning_safety_margin,
                replan_hysteresis_m=self.dynamic_replanning_hysteresis,
            )
        self._recreate_dynamic_replanner_timer()
        return True, self._dynamic_replanning_status_message()

    def _create_backend_api_services(self) -> None:
        from simlab.model_registry import ModelRegistry
        self.model_registry = ModelRegistry(self)
        from simlab.model_calibration import ModelCalibration
        self.model_calibration = ModelCalibration(self)
        from simlab.srv import ControllerConfiguration
        self.node.create_service(
            ControllerConfiguration, '/backend/controller_configuration',
            self._controller_configuration_callback)
        self.node.create_service(
            BackendRobotCommand,
            "/backend/robot_command",
            self._backend_robot_command_callback,
        )
        self.node.create_service(
            BackendWorldCommand,
            "/backend/world_command",
            self._backend_world_command_callback,
        )
        self.node.create_service(
            BackendPoseCommand,
            "/backend/pose_command",
            self._backend_pose_command_callback,
        )
        self.node.create_service(
            BackendWaypointCommand,
            "/backend/waypoint_command",
            self._backend_waypoint_command_callback,
        )
        self.node.get_logger().info(
            "Backend API ready: /backend/robot_command, /backend/world_command, "
            "/backend/pose_command, /backend/waypoint_command"
        )

    def _controller_configuration_callback(self, request, response):
        from simlab.controller_configuration import controller_configuration
        from simlab.controllers import DEFAULT_CONTROLLER_CLASSES
        try:
            if request.operation == 'list':
                response.configuration_json = json.dumps({'robots': [
                    {'index': i, 'prefix': robot.prefix, 'controllers': [cls.registry_name for cls in DEFAULT_CONTROLLER_CLASSES
                        if cls.tuning_fields and cls.registry_name in robot.list_controllers()]} for i, robot in enumerate(self.robots)]})
                response.success, response.message = True, 'available robots'
                return response
            robot = self._robot_for_api(request.robot_index)
            if robot is None:
                raise ValueError('invalid robot_index')
            response.configuration_json = controller_configuration(robot, request)
            response.success, response.message = True, 'effective controller configuration'
        except Exception as exc:
            response.success, response.message = False, str(exc)
        return response

    def _robot_for_api(self, robot_index: int) -> Robot | None:
        if 0 <= int(robot_index) < len(self.robots):
            return self.robots[int(robot_index)]
        self.node.get_logger().warn(f"Backend API rejected invalid robot_index={robot_index}.")
        return None

    @staticmethod
    def _api_response(response, success: bool, message: str):
        response.success = bool(success)
        response.message = str(message)
        return response

    def _select_robot_for_api(self, robot_index: int) -> tuple[bool, str]:
        robot = self._robot_for_api(robot_index)
        if robot is None:
            return False, f"invalid robot_index={robot_index}"
        self.set_robot_selected(robot.k_robot)
        return True, f"selected {robot.prefix}"

    def _cmd_replay_controller(self, robot: Robot):
        controller = robot.controller_instance("CmdReplay")
        if controller is None or not hasattr(controller, "load_profile"):
            return None
        return controller

    def select_robot(self, robot_index: int) -> tuple[bool, str]:
        return self._select_robot_for_api(robot_index)

    def set_robot_controller(self, robot: Robot, controller_name: str) -> tuple[bool, str]:
        if controller_name not in robot.list_controllers():
            return False, f"unknown controller '{controller_name}'"
        if not robot.set_controller(controller_name):
            return False, (getattr(robot, "controller_selection_error", "") or
                           f"controller {controller_name} rejected for {robot.prefix}")
        robot.motion_request_revision = getattr(robot, 'motion_request_revision', 0) + 1
        self._notify_state_changed(robot)
        return True, f"controller set to {controller_name} for {robot.prefix}"

    def set_robot_planner(self, robot: Robot, planner_name: str) -> tuple[bool, str]:
        if planner_name not in robot.list_planners():
            return False, f"unknown planner '{planner_name}'"
        robot.set_planner(planner_name)
        self._notify_state_changed(robot)
        return True, f"planner set to {planner_name} for {robot.prefix}"

    def set_robot_task_planner(self, robot: Robot, planner_name: str) -> tuple[bool, str]:
        from simlab.whole_body_execution import configure
        if planner_name != 'endpoint' and not robot.task_based_controller:
            return False, 'Switch to task_space before selecting a whole-body task planner'
        try:
            result = configure(self, robot, planner_name)
        except Exception as error:
            return False, f'Task planner selection failed: {error}'
        self._notify_state_changed(robot)
        return result

    def task_planner_status(self, robot):
        config = getattr(robot, '_whole_body_configuration', None)
        if config is None:
            return dict(name='endpoint', ready=robot.planning_client.ready('endpoint'), preparing=False)
        from simlab.whole_body_execution import ready
        prepared = ready(self, robot)
        return dict(name=config['planner'], ready=prepared,
                    preparing=False)

    def set_robot_control_space(self, robot: Robot, control_space_name: str) -> tuple[bool, str]:
        if control_space_name not in robot.list_control_spaces():
            return False, f"unknown control space '{control_space_name}'"
        if robot.control_mode in (ControlMode.REPLAY, ControlMode.REPLAY_SETTLE):
            return False, f"control-space switch rejected for {robot.prefix}; CmdReplay is active"
        if robot.task_based_controller and control_space_name == ControlSpace.JOINT_SPACE:
            ok, message = self._hold_measured_joint_space(robot)
            if not ok:
                return False, message
        robot.set_control_space(control_space_name)
        robot.motion_request_revision = getattr(robot, 'motion_request_revision', 0) + 1
        self._notify_state_changed(robot)
        return True, f"control space set to {control_space_name} for {robot.prefix}"

    def _hold_measured_joint_space(self, robot: Robot) -> tuple[bool, str]:
        """Capture one measured configuration before replacing task-mode goals."""
        state = robot.get_state()
        pose = np.asarray(state['pose'], dtype=float).copy()
        joints = np.asarray(state['q'], dtype=float)[:4].copy()
        if (state['status'] != 'active' or pose.shape != (6,) or joints.shape != (4,)
                or not np.all(np.isfinite(np.r_[pose, joints]))):
            return False, 'Joint-space switch requires a valid measured configuration'
        # Convert the same captured NED pose, not the old vehicle/task marker.
        vehicle_map = PoseX.from_pose(xyz=pose[:3], rot=pose[3:],
            rot_rep='euler_xyz', frame='NED').get_pose_as_Pose_msg(frame='NWU')
        vehicle_world = robot.try_transform_pose(vehicle_map, target_frame=self.world_frame,
            source_frame=robot.map_frame, warn_context='joint-space state capture')
        if vehicle_world is None:
            return False, 'Joint-space switch requires the measured vehicle world transform'
        xyz = [vehicle_world.position.x, vehicle_world.position.y, vehicle_world.position.z]
        quat = [vehicle_world.orientation.x, vehicle_world.orientation.y,
                vehicle_world.orientation.z, vehicle_world.orientation.w]
        try:
            world_pose = np.r_[xyz, Rotation.from_quat(quat).as_euler('xyz')]
            arm_local = np.asarray(robot.fk_eval(joints, np.zeros(6), np.zeros(6),
                ARM_DEFAULTS.tipOffset)[-1], dtype=float).ravel()
            arm_world = np.asarray(robot.fk_eval(joints, ARM_DEFAULTS.base_T0_new, world_pose,
                ARM_DEFAULTS.tipOffset)[-1], dtype=float).ravel()
            if not np.all(np.isfinite(np.r_[world_pose, arm_local, arm_world])):
                raise ValueError('nonfinite FK')
            arm_marker = PoseX.from_pose(xyz=arm_local[:3], rot=arm_local[3:],
                rot_rep='quat_wxyz', frame='NWU').get_pose_as_Pose_msg()
            task_marker = PoseX.from_pose(xyz=arm_world[:3], rot=arm_world[3:],
                rot_rep='quat_wxyz', frame='NWU').get_pose_as_Pose_msg()
        except (ValueError, RuntimeError) as error:
            return False, f'Joint-space state capture failed: {error}'
        gate = getattr(robot, 'execution_gate', None)
        was_authorized = gate is not None and gate.authorized
        active_components = set(getattr(gate, 'active_components', ('vehicle', 'manipulator')))
        # Cancel pending/old plans before re-enabling the joint-space sampler.
        robot.abrupt_planner_stop(publish_zero=False)
        self.vehicle_waypoint_missions[robot.k_robot].stop()
        robot.pose_command = pose.tolist()  # retain measured roll/pitch too
        robot.arm.q_command = joints.tolist()
        robot._clear_task_reference_derivatives()
        robot._arm_feedback_hold = True  # do not re-solve a held pose on another IK branch
        robot._arm_target_initialized = True
        robot.enable_planner_output()
        with self._target_state_lock:
            self._robot_targets[robot.k_robot] = [vehicle_world, arm_marker, task_marker]
            self._mark_task_target_changed(robot)
        if was_authorized:
            robot.authorize_motion(components=active_components)
        return True, 'Joint-space targets initialized from measured state'

    def set_robot_dynamics_profile(self, robot: Robot, profile_name: str, on_success=None) -> tuple[bool, str]:
        if "real" in robot.prefix:
            return False, f"dynamics profiles are disabled for real robot {robot.prefix}"
        if profile_name not in robot.list_dynamics_profiles():
            return False, f"unknown dynamics profile '{profile_name}'"
        def applied():
            self._notify_state_changed(robot)
            if on_success is not None:
                on_success()
        robot.apply_dynamics_profile(profile_name, on_success=applied)
        return True, f"dynamics profile request sent for {robot.prefix}: {profile_name}"

    def set_world_profile(self, profile_name: str) -> tuple[bool, str]:
        profile_name = str(profile_name or "").strip()
        if profile_name not in list_world_profiles():
            return False, f"unknown world profile '{profile_name}'"
        profile = load_world_profile(profile_name, self.node)
        if not profile:
            return False, f"failed to load world profile '{profile_name}'"
        try:
            obstacle_msg = dynamic_obstacles_from_world_profile(profile, self.world_frame)
        except Exception as exc:
            return False, f"invalid world profile '{profile_name}': {exc}"
        if not self._apply_dynamic_obstacles(obstacle_msg, f"world profile '{profile_name}'"):
            return False, f"dynamic obstacle simulator is not ready for world profile '{profile_name}'"
        self._reset_dynamic_replanner_history(reset_count=True)
        return True, f"world profile request sent: {profile_name}"

    def dynamic_obstacle_snapshot_for_recording(self):
        return copy.deepcopy(self.dynamic_obstacle_snapshot)

    def _on_dynamic_obstacle_snapshot(self, message):
        # Only authoritative publications update the editing/recording snapshot.
        self.dynamic_obstacle_snapshot = copy.deepcopy(message)

    def clear_dynamic_obstacles(self) -> tuple[bool, str]:
        if not self._edit_obstacles('clear'):
            return False, "dynamic obstacle simulator is not ready"
        self._reset_dynamic_replanner_history(reset_count=True)
        return True, "dynamic obstacle clear request sent"

    def _edit_obstacles(self, operation, items=(), ids=()):
        from simlab.srv import EditDynamicObstacles
        if not self.obstacle_edit_client.service_is_ready():
            return False
        request = EditDynamicObstacles.Request(operation=operation, ids=list(ids))
        request.obstacles.header.frame_id = self.world_frame
        request.obstacles.obstacles = list(items)
        def done(future):
            try:
                result = future.result()
                log = self.node.get_logger().info if result.success else self.node.get_logger().warn
                log(f'Obstacle {operation}: {result.message}')
            except Exception as exc:
                self.node.get_logger().warn(f'Obstacle {operation} failed: {exc}')
        self.obstacle_edit_client.call_async(request).add_done_callback(done)
        return True

    def _reset_dynamic_replanner_history(self, *, reset_count: bool = False) -> None:
        for replanner in self.dynamic_replanners.values():
            replanner.reset_history(reset_count=reset_count)

    def _apply_dynamic_obstacles(self, obstacle_msg, label: str) -> bool:
        if obstacle_msg is None:
            return True
        if obstacle_msg.header.frame_id != self.world_frame:
            raise ValueError(f"{label}: expected frame {self.world_frame}")
        # Robot records describe observed entities, never editable simulated objects.
        editable = [item for item in obstacle_msg.obstacles
                    if not item.owner_robot and item.source != 'robot']
        return self._edit_obstacles('replace', editable)

    def select_replay_profile(self, robot: Robot, profile_name: str) -> tuple[bool, str]:
        controller = self._cmd_replay_controller(robot)
        if controller is None:
            return False, f"{robot.prefix} has no CmdReplay controller"
        if hasattr(robot, "cancel_replay_settle"):
            robot.cancel_replay_settle(mark_failed=False)
        if hasattr(robot, "_stop_replay_session_recording"):
            robot._stop_replay_session_recording("profile_changed")
        ok = controller.load_profile(profile_name)
        if not ok:
            return False, "replay profile rejected"
        if robot.controller_name != "CmdReplay":
            self.node.get_logger().info(
                f"Choose the CmdReplay controller for {robot.prefix} before starting playback."
            )
        self._notify_state_changed(robot)
        return True, f"replay profile {profile_name} selected for {robot.prefix}"

    def replay_recording_enabled(self, robot: Robot) -> bool:
        controller = self._cmd_replay_controller(robot)
        return controller is not None and controller.recording_enabled()

    def set_replay_recording(self, robot: Robot, enabled: bool) -> tuple[bool, str]:
        controller = self._cmd_replay_controller(robot)
        if controller is None:
            return False, 'CmdReplay unavailable'
        if controller.playback_status() not in ('stopped', 'complete', 'error', 'no_csv'):
            return False, 'Stop replay before changing its recording setting'
        controller.set_recording_enabled(enabled)
        self._notify_state_changed(robot)
        return True, f'Replay recording {"enabled" if enabled else "disabled"} for {robot.prefix}'

    def start_replay(self, robot: Robot) -> tuple[bool, str]:
        controller = self._cmd_replay_controller(robot)
        if controller is None:
            return False, f"{robot.prefix} has no CmdReplay controller"
        if robot.controller_name != "CmdReplay":
            return False, f"choose CmdReplay controller for {robot.prefix} before replay"
        if hasattr(controller, "has_valid_playback") and not controller.has_valid_playback():
            return False, f"CmdReplay profile is not selected or has no valid samples for {robot.prefix}"
        if getattr(robot, '_replay_reset_pending', False) or controller.playback_status() in ('resetting', 'armed', 'running'):
            return False, 'replay already preparing or running; stop it before starting another execution'
        if any(mode in ('track_reference', 'hold_initial') for mode in (
                controller.vehicle_subsystem_mode(), controller.manipulator_subsystem_mode())):
            feedback = robot.controller_instance(controller.feedback_controller_name())
            if feedback is None or robot._controller_is_replay(feedback):
                return False, 'requested feedback controller is unavailable'
            if controller.vehicle_subsystem_mode() in ('track_reference', 'hold_initial'):
                reason = Robot.vehicle_controller_configuration_error(robot, feedback)
                if reason:
                    return False, reason

        robot._hold_after_arm_replay = False
        if not robot.activate_cmd_replay_controller():
            return False, f"CmdReplay activation failed for {robot.prefix}"
        request = controller.build_reset_request()
        Robot.prepare_replay_reset_request(robot, request)
        if not controller.begin_sequence(request.hold_commands):
            return False, f"CmdReplay reset rejected for {robot.prefix}"
        execution_id = controller.execution_id
        mode_epoch = getattr(robot, '_control_mode_epoch', 0)
        robot._replay_reset_pending = True

        def _still_preparing():
            return (getattr(robot, '_control_mode_epoch', 0) == mode_epoch
                    and robot.control_mode == ControlMode.REPLAY
                    and controller.execution_id == execution_id
                    and controller.playback_status() == 'resetting'
                    and robot.controller_name == 'CmdReplay')

        def _fail_replay_reset():
            if not _still_preparing():
                return
            robot._replay_reset_pending = False
            controller.mark_reset_failed()
            robot.publish_commands([0.0] * 6, [0.0] * 5)

        if hasattr(controller, "reset_mode") and controller.reset_mode() == "controller_settle":
            def _settle_after_dynamics():
                if _still_preparing():
                    robot._replay_reset_pending = False
                    robot.start_replay_controller_settle(controller)
            robot.apply_sim_dynamics_from_reset_request(
                request,
                on_success=_settle_after_dynamics,
                on_failure=_fail_replay_reset,
            )
            return True, f"CmdReplay controller-settle reset requested for {robot.prefix}"

        def _start_after_reset():
            if not _still_preparing():
                return
            robot._replay_reset_pending = False
            robot.set_control_mode(ControlMode.REPLAY)
            controller.mark_reset_succeeded()

        robot.reset_simulation_with_state(
            request,
            on_success=_start_after_reset,
            on_failure=_fail_replay_reset,
        )
        return True, f"CmdReplay reset requested for {robot.prefix}; execution_id={execution_id}"

    def stop_replay(self, robot: Robot) -> tuple[bool, str]:
        controller = self._cmd_replay_controller(robot)
        if controller is None:
            return False, f"{robot.prefix} has no CmdReplay controller"
        if hasattr(robot, "cancel_replay_settle"):
            robot.cancel_replay_settle(mark_failed=False)
        controller.stop_playback()
        robot._replay_reset_pending = False
        if hasattr(robot, "_stop_replay_session_recording"):
            robot._stop_replay_session_recording("stopped")
        robot.publish_commands([0.0] * 6, [0.0] * 5)
        return True, f"stopped CmdReplay for {robot.prefix}"

    def command_grasper(self, robot: Robot, action: str) -> tuple[bool, str]:
        if action not in ("open", "close"):
            return False, "grasper action must be 'open' or 'close'"
        ok = robot.command_grasper_from_menu(action)
        if ok:
            self._notify_state_changed(robot)
        return ok, f"grasper {action} requested for {robot.prefix}" if ok else f"grasper {action} rejected for {robot.prefix}"

    def set_robot_ik_align_vehicle_heading(self, robot: Robot, enabled: bool) -> tuple[bool, str]:
        if not isinstance(enabled, bool):
            return False, 'Vehicle heading alignment setting must be boolean'
        robot.ik_align_vehicle_heading = enabled
        self._notify_state_changed(robot)
        return True, f'IK vehicle heading alignment with selected task axis {"enabled" if enabled else "disabled"} for {robot.prefix}; applies to the next plan'

    def set_robot_ik_tool_axis(self, robot: Robot, axis) -> tuple[bool, str]:
        axis = np.asarray(axis, dtype=float)
        if axis.shape != (3,) or not any(np.array_equal(axis, a) for a in np.eye(3)):
            return False, 'IK alignment axis must be +X, +Y or +Z'
        robot.ik_tool_axis = axis.copy()
        self._notify_state_changed(robot)
        return True, f"IK tool axis set for {robot.prefix}"

    def set_robot_ik_base_align_weight(self, robot: Robot, weight: float) -> tuple[bool, str]:
        weight = float(weight)
        if not np.isfinite(weight) or weight < 0:
            return False, 'IK base alignment weight must be finite and nonnegative'
        robot.ik_base_align_w = weight
        self._notify_state_changed(robot)
        return True, f"IK base align weight set for {robot.prefix}"

    def _clip_pose_to_environment_bounds(self, pose: Pose) -> tuple[Pose, bool]:
        clipped_pose = self._validated_pose(pose)
        p = clipped_pose.position
        clipped_xyz = self.fcl_world.enforce_bounds([p.x, p.y, p.z])
        clipped = not np.allclose([p.x, p.y, p.z], clipped_xyz)
        p.x, p.y, p.z = clipped_xyz
        return clipped_pose, clipped

    def set_vehicle_target(self, robot: Robot, pose: Pose, *, notify_view: bool = True) -> tuple[bool, str]:
        if getattr(self, 'scene_transition', False):
            return False, 'Target changes are paused during scene switching'
        try:
            vehicle, clipped = self._clip_pose_to_environment_bounds(pose)
            if not robot.task_based_controller:
                q = vehicle.orientation
                q.w, q.x, q.y, q.z = yaw_only_quat_wxyz([q.w, q.x, q.y, q.z]).tolist()
            targets = self.get_robot_targets(robot)
            world = self._world_arm_target(vehicle, targets[1])
        except (ValueError, RuntimeError) as error:
            return False, f'Vehicle target rejected: {error}'
        with self._target_state_lock:
            self._robot_targets[robot.k_robot] = [vehicle, targets[1], world]
            self._mark_task_target_changed(robot)
        if notify_view:
            self._notify_state_changed(robot)
        suffix = " within environment bounds" if clipped else ""
        return True, f"vehicle target set for {robot.prefix}{suffix}"

    def set_task_target_world(self, robot: Robot, pose: Pose, *, notify_view: bool = True) -> tuple[bool, str]:
        if getattr(self, 'scene_transition', False):
            return False, 'Target changes are paused during scene switching'
        try:
            world, clipped = self._clip_pose_to_environment_bounds(pose)
        except (ValueError, RuntimeError) as error:
            return False, f'World task target rejected: {error}'
        with self._target_state_lock:
            previous = self._targets_for_robot(robot)[2]
            a, b = previous.position, world.position
            same_position = np.allclose([a.x,a.y,a.z], [b.x,b.y,b.z], atol=1e-6, rtol=0.)
            qa, qb = previous.orientation, world.orientation
            orientation_changed = not np.allclose(
                np.outer([qa.w,qa.x,qa.y,qa.z], [qa.w,qa.x,qa.y,qa.z]),
                np.outer([qb.w,qb.x,qb.y,qb.z], [qb.w,qb.x,qb.y,qb.z]), atol=1e-10, rtol=0.)
            self._targets_for_robot(robot)[2] = world
            if not same_position or orientation_changed:
                self._mark_task_target_changed(robot)
        if notify_view:
            self._notify_state_changed(robot)
        suffix = " within environment bounds" if clipped else ""
        return True, f"world task target set for {robot.prefix}{suffix}"

    def set_task_target_arm_base(self, robot: Robot, pose: Pose, *, notify_view: bool = True) -> tuple[bool, str]:
        if getattr(self, 'scene_transition', False):
            return False, 'Target changes are paused during scene switching'
        try:
            arm = self._validated_pose(pose)
            self._validate_arm_base_target(arm)
            joints = robot.manipulator_inverse_kinematics(
                np.array([arm.position.x, arm.position.y, arm.position.z]))
            targets = self.get_robot_targets(robot)
            world = self._world_arm_target(targets[0], arm)
        except (ValueError, RuntimeError) as error:
            return False, f'Arm target rejected; previous target retained: {error}'
        with self._target_state_lock:
            self._robot_targets[robot.k_robot] = [targets[0], arm, world]
            self._mark_task_target_changed(robot)
        if not robot.task_based_controller:
            robot.arm.q_command = joints
        robot._arm_target_initialized = True
        robot._arm_feedback_hold = False
        if notify_view:
            self._notify_state_changed(robot)
        return True, f"arm-base task target set for {robot.prefix}"

    def add_vehicle_waypoint_for_robot(
        self,
        robot: Robot,
        pose: Pose | None = None,
        use_current_target: bool = True,
    ) -> tuple[bool, str]:
        if robot.task_based_controller:
            return False, "vehicle waypoints are only available for vehicle path planning"
        if not use_current_target and pose is not None:
            ok, message = self.set_vehicle_target(robot, pose)
            if not ok:
                return False, message
        count = self.vehicle_waypoint_missions[robot.k_robot].add_waypoint(self.get_robot_targets(robot)[0])
        robot.motion_request_revision = getattr(robot, 'motion_request_revision', 0) + 1
        self._notify_state_changed(robot)
        return True, f"added waypoint {count} for {robot.prefix}"

    def reset_vehicle_world(self, robot: Robot, pose: Pose) -> tuple[bool, str]:
        if "real" in robot.prefix:
            return False, f"world-frame reset is disabled for real robot {robot.prefix}"

        try:
            pose = self._validated_pose(pose)
        except ValueError as error:
            return False, f'World-frame reset rejected: {error}'
        xyz_world = np.array([pose.position.x, pose.position.y, pose.position.z], dtype=float)
        clipped_xyz = self.fcl_world.enforce_bounds(xyz_world)
        if not np.allclose(xyz_world, clipped_xyz):
            return (
                False,
                f"world-frame reset rejected for {robot.prefix}: "
                f"pose {xyz_world.round(3).tolist()} is outside environment bounds",
            )

        quat_world_wxyz = np.array(
            [pose.orientation.w, pose.orientation.x, pose.orientation.y, pose.orientation.z],
            dtype=float,
        )
        pose_map_ned = robot.world_nwu_to_map_ned(
            xyz_world_nwu=xyz_world.tolist(),
            quat_world_wxyz=quat_world_wxyz.tolist(),
            warn_context=f"reset_vehicle_world({robot.prefix})",
        )
        if pose_map_ned is None:
            return False, f"world-frame reset rejected for {robot.prefix}: TF is not ready"

        p_ned, rpy_ned = pose_map_ned
        request = ResetSimUvms.Request()
        request.reset_vehicle = True
        request.reset_manipulator = False
        request.hold_commands = True
        request.use_vehicle_state = True
        request.vehicle_pose = [
            float(p_ned[0]),
            float(p_ned[1]),
            float(p_ned[2]),
            float(rpy_ned[0]),
            float(rpy_ned[1]),
            float(rpy_ned[2]),
        ]
        request.vehicle_twist = [0.0] * 6
        request.vehicle_wrench = [0.0] * 6
        request.use_manipulator_state = False

        self.clear_vehicle_waypoints_for_robot(robot.k_robot)

        expected_revision = getattr(robot, 'motion_request_revision', 0) + 1
        def _start_feedback_hold_after_reset() -> None:
            if getattr(robot, 'motion_request_revision', 0) != expected_revision:
                return
            robot.set_control_mode(ControlMode.PLANNER)
            robot.hold_pose_with_feedback(list(request.vehicle_pose))
            robot.release_simulation(on_success=lambda: robot.authorize_motion())

        robot.reset_simulation_with_state(request, on_success=_start_feedback_hold_after_reset)
        return (
            True,
            f"world-frame vehicle reset requested for {robot.prefix} at "
            f"{xyz_world.round(3).tolist()}; feedback hold will start after reset",
        )

    def robot_api_state(self, robot):
        def pose_values(pose):
            p, q = pose.position, pose.orientation
            return {'position': [p.x, p.y, p.z], 'quaternion_xyzw': [q.x, q.y, q.z, q.w]}
        replay = self._cmd_replay_controller(robot)
        mission = self.vehicle_waypoint_missions[robot.k_robot]
        vehicle, arm, task = self.get_robot_targets(robot)
        whole_body_motion = getattr(robot, '_whole_body_motion', None)
        task_planner = self.task_planner_status(robot)
        return {
            'robot_index': robot.k_robot, 'robot_prefix': robot.prefix,
            'selected_robot_index': None if self.robot_selected is None else self.robot_selected.k_robot,
            'controller': robot.controller_name, 'planner': robot.planner_name,
            'control_space': robot.control_space,
            'ik_align_vehicle_heading': robot.ik_align_vehicle_heading,
            'task_planner': task_planner['name'],
            'task_planner_ready': task_planner['ready'],
            'whole_body_motion': (None if whole_body_motion is None else dict(
                finished=whole_body_motion['finished'], duration=whole_body_motion['sampler'].duration,
                validation=whole_body_motion['metadata'])),
            'dynamics_profile': robot.active_dynamics_profile,
            'replay_profile': None if replay is None else replay.profile_name,
            'replay_recording_enabled': self.replay_recording_enabled(robot),
            'available': {
                'controllers': robot.list_controllers(), 'planners': robot.list_planners(),
                'control_spaces': robot.list_control_spaces(),
                'dynamics_profiles': robot.list_dynamics_profiles(),
                'replay_profiles': [] if replay is None else replay.list_profiles(),
            },
            'targets': {'vehicle': pose_values(vehicle), 'arm_base': pose_values(arm), 'world_task': pose_values(task)},
            'waypoints': [pose_values(pose) for pose in mission.waypoints],
            'waypoint_mission': {'executing': mission.executing, 'state': mission.state,
                                 'current_index': mission.current_index, 'active_index': mission.active_index},
            'recording': self.mcap_recording_active,
            'recording_session': self.recording.snapshot(),
        }

    def _backend_robot_command_callback(self, request, response):
        command = str(request.command).strip()
        if command in ('stop_recording', 'stop_mcap_recording'):
            expected_session = str(getattr(request, 'name', '')).strip()
            if expected_session and expected_session != self.recording.session_id:
                return self._api_response(response, False, 'Recording session ID differs; current session retained.')
        if command in ('start_video_recording', 'start_synchronized_recording', 'save_rviz_picture', 'stop_recording'):
            if command == 'stop_recording':
                ok = self.recording.stop()
            else:
                mode = dict(start_video_recording='both', start_synchronized_recording='both',
                            save_rviz_picture='picture')[command]
                ok = self.recording.start(mode)
            return self._api_response(response, ok, f'{command} {"requested" if ok else "rejected"}')
        if command == "start_mcap_recording":
            ok = self.start_mcap_recording()
            message = "MCAP recording start requested" if ok else "MCAP recording start rejected"
            return self._api_response(response, ok, message)
        if command == "stop_mcap_recording":
            ok = self.stop_mcap_recording()
            message = "MCAP recording stop requested" if ok else "MCAP recording stop rejected"
            return self._api_response(response, ok, message)

        robot = self._robot_for_api(request.robot_index)
        if command != "select_robot" and robot is None:
            return self._api_response(response, False, f"invalid robot_index={request.robot_index}")

        try:
            if command == "select_robot":
                return self._api_response(response, *self.select_robot(request.robot_index))
            if robot is None:
                return self._api_response(response, False, f"invalid robot_index={request.robot_index}")
            if command.startswith('calibration_'):
                return self._api_response(response, *self.model_calibration.command(
                    robot, command.removeprefix('calibration_'), request.name or ('all' if command=='calibration_apply' else 'vehicle')))
            if command == 'get_state':
                return self._api_response(response, True, json.dumps(self.robot_api_state(robot), allow_nan=False))
            if command == 'set_task_planner':
                return self._api_response(response, *self.set_robot_task_planner(robot, request.name))
            if command == 'hold_arm':
                robot.start_arm_hold(request.name or 'PID')
                return self._api_response(response, True, json.dumps({'holding': True, 'position': robot._arm_hold_target.tolist()}))
            if command == 'replay_start_from_hold':
                robot.start_arm_replay_from_hold(self._cmd_replay_controller(robot))
                return self._api_response(response, True, 'Arm reference playback started from hold')
            if command == "stop_execution":
                self.vehicle_waypoint_missions[robot.k_robot].stop()
                robot.stop_execution()
                return self._api_response(response, True, 'Execution stopped; effort zero, physics pause state unchanged')
            if command == "set_controller":
                return self._api_response(response, *self.set_robot_controller(robot, request.name))
            if command == "set_planner":
                return self._api_response(response, *self.set_robot_planner(robot, request.name))
            if command == "set_control_space":
                return self._api_response(response, *self.set_robot_control_space(robot, request.name))
            if command == "set_dynamics_profile":
                return self._api_response(response, *self.set_robot_dynamics_profile(robot, request.name))
            if command == "plan_execute":
                return self._api_response(response, self.plan_execute_robot(robot), f"plan_execute requested for {robot.prefix}")
            if command == "set_sensor_noise":
                setting = request.name.strip().lower()
                if setting not in ("on", "off", "true", "false"):
                    return self._api_response(response, False, "name must be on or off")
                queued = robot.set_sensor_noise(setting in ("on", "true"))
                return self._api_response(response, queued,
                    "sensor-noise request queued; applied state is in dynamic_joint_states"
                    if queued else "simulated vehicle sensor-noise service unavailable")
            if command == "reset_simulation":
                return self._api_response(response, self.reset_robot_simulation(robot), f"reset requested for {robot.prefix}")
            if command == "release_simulation":
                return self._api_response(
                    response,
                    self.release_robot_simulation(robot, feedback_hold=True),
                    f"release with feedback hold requested for {robot.prefix}",
                )
            if command == "release_simulation_raw":
                return self._api_response(response, self.release_robot_simulation(robot, feedback_hold=False), f"raw release requested for {robot.prefix}")
            if command in ("hold_current_state", "hold_current_vehicle_pose"):
                return self._api_response(response, *self.hold_robot_current_state(robot))
            if command == "release_and_hold":
                return self._api_response(response, *self.hold_robot_current_state(robot, release_if_held=True))
            if command == "replay_select_profile":
                return self._api_response(response, *self.select_replay_profile(robot, request.name))
            if command == 'replay_set_recording':
                setting = request.name.strip().lower()
                if setting not in ('on', 'off', 'true', 'false'):
                    return self._api_response(response, False, 'name must be on or off')
                return self._api_response(response, *self.set_replay_recording(robot, setting in ('on', 'true')))
            if command == "replay_start":
                return self._api_response(response, *self.start_replay(robot))
            if command == 'replay_status':
                controller = self._cmd_replay_controller(robot)
                if controller is None:
                    return self._api_response(response, False, 'CmdReplay unavailable')
                status = controller.execution_snapshot()
                status.update(robot_prefix=robot.prefix, commands_held=bool(robot.sim_reset_hold),
                              reset_pending=bool(getattr(robot, '_replay_reset_pending', False)))
                return self._api_response(response, True, json.dumps(status, allow_nan=False))
            if command == "replay_stop":
                if request.name:
                    controller = self._cmd_replay_controller(robot)
                    if controller is None or getattr(controller, 'execution_id', '') != request.name:
                        return self._api_response(response, False, 'execution_id mismatch; nothing stopped')
                return self._api_response(response, *self.stop_replay(robot))
            if command == "grasper":
                return self._api_response(response, *self.command_grasper(robot, request.name))
            if command == 'set_ik_align_vehicle_heading':
                if request.name not in ('on', 'off'):
                    return self._api_response(response, False, 'Use name: on or off')
                return self._api_response(response, *self.set_robot_ik_align_vehicle_heading(robot, request.name == 'on'))
            if command == "set_ik_tool_axis":
                return self._api_response(response, *self.set_robot_ik_tool_axis(robot, request.vector3))
            if command == "set_ik_base_align_weight":
                return self._api_response(response, *self.set_robot_ik_base_align_weight(robot, request.scalar))
        except Exception as exc:
            return self._api_response(response, False, f"{command} failed: {exc}")

        return self._api_response(response, False, f"unknown backend robot command '{command}'")

    def _backend_world_command_callback(self, request, response):
        command = str(request.command).strip()
        try:
            if command in ('enable_dynamic_replanning', 'set_dynamic_replanning'):
                values = [request.rate, request.cooldown, request.lookahead_time,
                          request.safety_margin, request.replan_hysteresis]
                if not np.isfinite(values).all():
                    return self._api_response(response, False, 'Dynamic replanning values must be finite')
            if command == "set_world_profile":
                return self._api_response(response, *self.set_world_profile(request.name))
            if command == "clear_dynamic_obstacles":
                return self._api_response(response, *self.clear_dynamic_obstacles())
            if command == "enable_dynamic_replanning":
                return self._api_response(
                    response,
                    *self.set_dynamic_replanning(
                        enabled=True,
                        rate=request.rate if request.rate > 0.0 else None,
                        cooldown=request.cooldown if request.cooldown > 0.0 else None,
                        lookahead_time=request.lookahead_time if request.lookahead_time > 0.0 else None,
                        safety_margin=request.safety_margin if request.safety_margin > 0.0 else None,
                        replan_hysteresis=request.replan_hysteresis if request.replan_hysteresis > 0.0 else None,
                    ),
                )
            if command == "disable_dynamic_replanning":
                return self._api_response(response, *self.set_dynamic_replanning(enabled=False))
            if command == "set_dynamic_replanning":
                return self._api_response(
                    response,
                    *self.set_dynamic_replanning(
                        enabled=bool(request.enabled),
                        rate=request.rate if request.rate > 0.0 else None,
                        cooldown=request.cooldown if request.cooldown > 0.0 else None,
                        lookahead_time=request.lookahead_time if request.lookahead_time > 0.0 else None,
                        safety_margin=request.safety_margin if request.safety_margin > 0.0 else None,
                        replan_hysteresis=request.replan_hysteresis if request.replan_hysteresis > 0.0 else None,
                    ),
                )
            if command == "dynamic_replanning_status":
                return self._api_response(response, *self.dynamic_replanning_status())
        except Exception as exc:
            return self._api_response(response, False, f"{command} failed: {exc}")

        return self._api_response(response, False, f"unknown backend world command '{command}'")

    def _backend_pose_command_callback(self, request, response):
        robot = self._robot_for_api(request.robot_index)
        if robot is None:
            return self._api_response(response, False, f"invalid robot_index={request.robot_index}")
        command = str(request.command).strip()
        try:
            if command == "set_vehicle_target":
                return self._api_response(response, *self.set_vehicle_target(robot, request.pose))
            if command == "set_task_target_world":
                return self._api_response(response, *self.set_task_target_world(robot, request.pose))
            if command == "set_task_target_arm_base":
                return self._api_response(response, *self.set_task_target_arm_base(robot, request.pose))
            if command == "add_waypoint":
                return self._api_response(
                    response,
                    *self.add_vehicle_waypoint_for_robot(
                        robot,
                        pose=request.pose,
                        use_current_target=request.use_current_target,
                    ),
                )
            if command == "reset_vehicle_world":
                return self._api_response(response, *self.reset_vehicle_world(robot, request.pose))
        except Exception as exc:
            return self._api_response(response, False, f"{command} failed: {exc}")
        return self._api_response(response, False, f"unknown backend pose command '{command}'")

    def _backend_waypoint_command_callback(self, request, response):
        robot = self._robot_for_api(request.robot_index)
        if robot is None:
            return self._api_response(response, False, f"invalid robot_index={request.robot_index}")
        command = str(request.command).strip()
        try:
            if command == "delete":
                ok = self.remove_vehicle_waypoint_for_robot(robot.k_robot, int(request.waypoint_index))
                return self._api_response(response, ok, f"delete waypoint {request.waypoint_index} for {robot.prefix}")
            if command == "clear":
                self.clear_vehicle_waypoints_for_robot(robot.k_robot)
                return self._api_response(response, True, f"cleared waypoints for {robot.prefix}")
            if command == "stop":
                self.stop_vehicle_waypoints_for_robot(robot)
                return self._api_response(response, True, f"stopped waypoint mission for {robot.prefix}")
            if command == "execute":
                ok = self.execute_vehicle_waypoints_for_robot(robot)
                return self._api_response(response, ok, f"execute waypoint mission for {robot.prefix}")
        except Exception as exc:
            return self._api_response(response, False, f"{command} failed: {exc}")
        return self._api_response(response, False, f"unknown backend waypoint command '{command}'")

    def _recording_state_changed(self):
        self.mcap_recording_active = self.recording.recorder_recording
        self._notify_state_changed()

    def start_mcap_recording(self, on_success=None) -> bool:
        return self.recording.start('mcap', on_success=on_success)

    def stop_mcap_recording(self, on_success=None) -> bool:
        return self.recording.stop(on_success=on_success)

    def reset_selected_simulation(self) -> bool:
        return self.reset_robot_simulation(self.selected_robot)

    def reset_robot_simulation(self, robot) -> bool:
        if "real" in robot.prefix:
            self.node.get_logger().warn(f"Reset Manager is disabled for real robot {robot.prefix}.")
            return False
        self.clear_vehicle_waypoints_for_robot(robot.k_robot)
        obstacles_cleared, obstacle_message = self.clear_dynamic_obstacles()
        if not obstacles_cleared:
            self.node.get_logger().warn(f"Reset continuing with uncleared dynamic obstacles: {obstacle_message}")
        robot.reset_simulation()
        return True

    def hold_robot_current_state(self, robot: Robot, *, release_if_held: bool = False) -> tuple[bool, str]:
        if robot.control_mode in (ControlMode.REPLAY, ControlMode.REPLAY_SETTLE):
            return False, f"feedback hold rejected for {robot.prefix}; CmdReplay is active"
        if release_if_held and robot.sim_reset_hold:
            admitted = self.release_robot_simulation(robot, feedback_hold=True)
            return admitted, f'Feedback hold release {"requested" if admitted else "rejected"} for {robot.prefix}'
        gate = getattr(robot, 'execution_gate', None)
        if gate is not None and not gate.ready():
            return False, f'Feedback hold requires fresh feedback and active controllers for {robot.prefix}'
        robot.set_control_mode(ControlMode.PLANNER)
        robot.hold_current_state_with_feedback()
        if not robot.authorize_motion():
            return False, f'Feedback hold authorization rejected for {robot.prefix}'
        robot.motion_request_revision = getattr(robot, 'motion_request_revision', 0) + 1
        return True, f"feedback hold authorized for {robot.prefix}"

    def release_selected_simulation(self, *, feedback_hold: bool = True) -> bool:
        return self.release_robot_simulation(self.selected_robot, feedback_hold=feedback_hold)

    def release_robot_simulation(self, robot, *, feedback_hold=True) -> bool:
        if "real" in robot.prefix:
            self.node.get_logger().warn(f"Reset Manager is disabled for real robot {robot.prefix}.")
            return False
        if feedback_hold and robot.sim_reset_hold:
            # Native release waits for resumed feedback before admitting a hold.
            # Stop cancels the transaction, so a late acknowledgement cannot arm it.
            return robot.release_simulation(on_success=lambda: self.hold_robot_current_state(robot))
        if feedback_hold:
            ok, message = self.hold_robot_current_state(robot, release_if_held=True)
            if not ok:
                self.node.get_logger().warn(message)
            return ok
        return robot.release_simulation()

    def plan_execute_selected(self) -> bool:
        return self.plan_execute_robot(self.selected_robot)

    def plan_execute_robot(self, robot) -> bool:
        if getattr(self, "scene_transition", False):
            return False
        if robot.controller_name == "CmdReplay":
            self.node.get_logger().warn(
                "Plan & Execute requires a feedback controller; choose PID/InvDyn/OGES first."
            )
            return False
        if robot.control_mode != ControlMode.PLANNER:
            controller_name = robot.controller_name
            if controller_name is None:
                self.node.get_logger().warn('Select a feedback controller before planning.')
                return False
            if not robot.set_controller(controller_name):
                return False

        if robot.task_based_controller:
            admitted = self.plan_task_trajectory(robot)
        elif self.vehicle_waypoint_missions[robot.k_robot].waypoints:
            return self.execute_vehicle_waypoints_for_robot(robot)
        else:
            admitted = self.plan_vehicle_trajectory(robot)
        if admitted:
            robot.motion_request_revision = getattr(robot, 'motion_request_revision', 0) + 1
        return bool(admitted)

    def selected_vehicle_waypoint_mission(self) -> VehicleWaypointMission:
        return self.vehicle_waypoint_missions[self.selected_robot.k_robot]

    def add_selected_vehicle_waypoint(self) -> int:
        if self.selected_robot.task_based_controller:
            self.node.get_logger().warn("Vehicle waypoints are only available for vehicle path planning.")
            return 0
        mission = self.selected_vehicle_waypoint_mission()
        count = mission.add_waypoint(self.target_vehicle_pose)
        self.node.get_logger().info(
            f"Added vehicle waypoint {count} for {self.selected_robot.prefix} at "
            f"[{self.target_vehicle_pose.position.x:.2f}, {self.target_vehicle_pose.position.y:.2f}, {self.target_vehicle_pose.position.z:.2f}]"
        )
        if mission.executing:
            self.node.get_logger().info(
                f"Extended active vehicle waypoint mission for {self.selected_robot.prefix}; "
                f"{len(mission.waypoints)} total waypoints queued."
            )
        return count

    def remove_last_selected_vehicle_waypoint(self) -> bool:
        mission = self.selected_vehicle_waypoint_mission()
        removed = mission.pop_last_waypoint()
        if removed is None:
            self.node.get_logger().warn(f"No vehicle waypoints to remove for {self.selected_robot.prefix}.")
            return False
        self.node.get_logger().info(
            f"Removed last vehicle waypoint for {self.selected_robot.prefix}; {len(mission.waypoints)} remaining."
        )
        return True

    def remove_vehicle_waypoint_for_robot(self, robot_k: int, waypoint_index: int) -> bool:
        robot = self.robots[robot_k]
        mission = self.vehicle_waypoint_missions[robot_k]
        was_executing = mission.executing
        removed_active_waypoint = mission.active_index == waypoint_index
        removed = mission.pop_waypoint(waypoint_index)
        if removed is None:
            self.node.get_logger().warn(
                f"No vehicle waypoint {waypoint_index + 1} to remove for {robot.prefix}."
            )
            return False
        if was_executing and removed_active_waypoint:
            mission.stop()
            robot.abrupt_planner_stop()
            self.node.get_logger().info(
                f"Removed active vehicle waypoint {waypoint_index + 1} for {robot.prefix}; mission stopped."
            )
        else:
            self.node.get_logger().info(
                f"Removed vehicle waypoint {waypoint_index + 1} for {robot.prefix}; {len(mission.waypoints)} remaining."
            )
        robot.motion_request_revision = getattr(robot, 'motion_request_revision', 0) + 1
        self._notify_state_changed(robot)
        return True

    def remove_selected_vehicle_waypoint_at(self, waypoint_index: int) -> bool:
        return self.remove_vehicle_waypoint_for_robot(self.selected_robot.k_robot, waypoint_index)

    def clear_selected_vehicle_waypoints(self) -> None:
        self.clear_vehicle_waypoints_for_robot(self.selected_robot.k_robot)

    def clear_vehicle_waypoints_for_robot(self, robot_k: int) -> None:
        robot = self.robots[robot_k]
        mission = self.vehicle_waypoint_missions[robot_k]
        mission.clear()
        robot.abrupt_planner_stop()
        self._clear_vehicle_waypoint_viz(robot)
        robot.motion_request_revision = getattr(robot, 'motion_request_revision', 0) + 1
        self._notify_state_changed(robot)
        self.node.get_logger().info(f"Cleared vehicle waypoints for {robot.prefix}.")

    def _clear_vehicle_waypoint_viz(self, robot: Robot) -> None:
        stamp_now = self.node.get_clock().now().to_msg()
        self.vehicle_waypoint_viz[robot.k_robot].clear(stamp_now, self.world_frame)
        if robot.planner is not None:
            robot.planner.clear_path(stamp_now, robot.world_frame)
        references = getattr(robot, 'reference_markers', None)
        if references is not None:
            references.clear(stamp_now)

    def stop_selected_execution(self):
        self.stop_robot_execution(self.selected_robot)

    def stop_robot_execution(self, robot):
        self.vehicle_waypoint_missions[robot.k_robot].stop()
        robot.stop_execution()

    def stop_selected_vehicle_waypoints(self) -> None:
        self.stop_vehicle_waypoints_for_robot(self.selected_robot)

    def stop_vehicle_waypoints_for_robot(self, robot) -> None:
        mission = self.vehicle_waypoint_missions[robot.k_robot]
        if not mission.executing and mission.state != 'queued':
            self.node.get_logger().info(f'No active vehicle waypoint mission for {robot.prefix}.')
            return
        mission.stop()
        robot.motion_request_revision = getattr(robot, 'motion_request_revision', 0) + 1
        robot.stop_vehicle_plan_with_feedback_hold()
        self._notify_state_changed(robot)
        self.node.get_logger().info(f'Stopped vehicle waypoint mission for {robot.prefix}.')

    def execute_selected_vehicle_waypoints(self) -> bool:
        return self.execute_vehicle_waypoints_for_robot(self.selected_robot)

    def execute_vehicle_waypoints_for_robot(self, robot) -> bool:
        if getattr(self, "scene_transition", False):
            return False
        if robot.control_mode in (ControlMode.REPLAY, ControlMode.REPLAY_SETTLE):
            self.node.get_logger().warn(
                f"Vehicle waypoint mission ignored for {robot.prefix}; CmdReplay is active."
            )
            return False
        if robot.task_based_controller:
            self.node.get_logger().warn("Vehicle waypoint missions are available only in joint-space vehicle planning mode.")
            return False

        mission = self.vehicle_waypoint_missions[robot.k_robot]
        if mission.executing or mission.state == 'queued':
            self.node.get_logger().info(
                f"Vehicle waypoint mission already running for {robot.prefix}; "
                f"{len(mission.waypoints) - mission.current_index} waypoint(s) remaining."
            )
            return False
        if robot.sim_reset_hold:
            if not mission.waypoints:
                self.node.get_logger().warn(f"No saved vehicle waypoints for {robot.prefix}.")
                return False

            robot.set_control_mode(ControlMode.PLANNER)
            robot.hold_current_state_with_feedback()

            mode_epoch = getattr(robot, '_control_mode_epoch', 0)
            def _start_after_release() -> None:
                if (robot.control_mode != ControlMode.PLANNER
                        or getattr(robot, '_control_mode_epoch', 0) != mode_epoch
                        or mission.state != 'queued'):
                    return
                if mission.executing:
                    return
                if not mission.start():
                    self.node.get_logger().warn(f"No saved vehicle waypoints for {robot.prefix}.")
                    return
                self.node.get_logger().info(
                    f"Executing {len(mission.waypoints)} vehicle waypoints for {robot.prefix} after release."
                )
                self._dispatch_vehicle_waypoint_if_ready(robot, mission)

            mission.state = 'queued'
            if not robot.release_simulation(on_success=_start_after_release, on_failure=mission.stop):
                mission.stop()
                return False
            robot.motion_request_revision = getattr(robot, 'motion_request_revision', 0) + 1
            self.node.get_logger().info(
                f"Vehicle waypoint mission for {robot.prefix} queued until reset hold is released."
            )
            return True
        robot.set_control_mode(ControlMode.PLANNER)
        if not mission.start():
            self.node.get_logger().warn(f"No saved vehicle waypoints for {robot.prefix}.")
            return False

        self.node.get_logger().info(
            f"Executing {len(mission.waypoints)} vehicle waypoints for {robot.prefix}."
        )
        robot.abrupt_planner_stop()
        admitted = self._dispatch_vehicle_waypoint_if_ready(robot, mission)
        if admitted:
            robot.motion_request_revision = getattr(robot, 'motion_request_revision', 0) + 1
        return admitted

    def publish_fcl_environment_aabb_callback(self):
        stamp_now = self.node.get_clock().now().to_msg()
        min_marker, max_marker = geometry.visualize_min_max_coords(self.fcl_world.min_coords,
                                                                         self.fcl_world.max_coords,
                                                                           self.fcl_world.floor_depth, self.world_frame)
        min_marker.header.stamp = stamp_now
        max_marker.header.stamp = stamp_now
        self.env_aabb_pub.publish(min_marker)
        self.env_aabb_pub.publish(max_marker)

    def format_robot_metrics_overlay_text(self) -> str:
        def number(value, precision=3):
            try:
                value = float(value)
            except (TypeError, ValueError):
                return "unavailable"
            return f"{value:.{precision}f}" if np.isfinite(value) else "unavailable"

        def total(values, keys):
            try:
                numbers = np.asarray([values[key] for key in keys], dtype=float)
            except (KeyError, TypeError, ValueError):
                return float('nan')
            return float(np.sum(numbers)) if np.all(np.isfinite(numbers)) else float('nan')

        lines = ['Robot Control Status', '']
        for index, robot in enumerate(self.robots):
            metrics = robot.get_energy_metrics()
            tracking = robot.get_controller_performance_metrics()
            mission = self.vehicle_waypoint_missions[robot.k_robot]
            state = robot.get_state()
            ned_vel = np.asarray(state.get("ned_vel", []), dtype=float).reshape(-1)
            linear_speed_mps = (float(np.linalg.norm(ned_vel[:3]))
                                if ned_vel.size >= 3 and np.all(np.isfinite(ned_vel[:3]))
                                else float('nan'))
            selected = ' *' if robot == self.selected_robot else ''
            hold_state = 'HELD' if robot.sim_reset_hold else 'RELEASED'
            total_energy = total(metrics, ('vehicle_control_energy_abs', 'arm_control_energy_abs'))
            total_power = total(metrics, ('vehicle_control_power_abs', 'arm_control_power_abs'))
            receive_age = tracking.get('feedback_age_sec', float('nan'))
            if (tracking.get('feedback_valid') is False or
                    (tracking.get('active', False) and not tracking.get('valid', False))):
                # Energy counters and speed can otherwise look current after
                # the tracking pipeline has rejected stale feedback.
                total_energy = total_power = linear_speed_mps = float('nan')
            if index > 0:
                lines.append('-' * 72)
            if mission.executing:
                active_idx = mission.active_display_index()
                active_label = active_idx + 1 if active_idx is not None else mission.current_index + 1
                waypoint_info = f"WP {active_label}/{len(mission.waypoints)} {mission.state.upper()}"
            elif mission.waypoints:
                waypoint_info = f"WP queued {len(mission.waypoints)}"
            else:
                waypoint_info = "WP none"
            lines.append(
                f"{metrics.get('prefix', robot.prefix)}{selected} | {hold_state} | {robot.controller_name} | "
                f"v {number(linear_speed_mps)} m/s | payload {number(metrics.get('arm_payload_mass'))} kg | "
                f"g {number(metrics.get('arm_gravity'))} m/s² | {waypoint_info}"
            )
            if not tracking.get('active', False):
                lines.append('Tracking: inactive')
            elif not tracking.get('valid', False):
                reason = str(tracking.get('status', 'missing valid measurements'))
                lines.append(f'Tracking: unavailable ({reason})')
            else:
                value = lambda key: number(tracking.get(key))
                lines.append(
                    f"score {value('tracking_score')} (time RMS {value('tracking_score_rms')}) | "
                    f"nXTE {value('vehicle_n_cross_track')} | nATE {value('vehicle_n_along_track')} | "
                    f"nVel {value('vehicle_n_linear_velocity')} | nAtt SO(3)/π {value('vehicle_n_attitude')} | "
                    f"nArm {value('arm_n_position')}"
                )
                if tracking.get('tool_valid', False):
                    lines.append(
                        f"Tool reference tracking: position {value('tool_position_error_m')} m "
                        f"(time RMS {value('tool_position_error_m_rms')}) | "
                        f"orientation SO(3) {value('tool_attitude_error_rad')} rad "
                        f"(time RMS {value('tool_attitude_error_rad_rms')})"
                    )
                else:
                    lines.append('Tool reference tracking: unavailable')
                band_status = 'dwell confirmed' if tracking.get('settled', False) else 'dwell not confirmed'
                lines.append(
                    f"Valid duration {value('valid_duration_sec')} s | coverage {value('coverage_fraction')} | "
                    f"score band: {band_status} ({value('within_tolerance_duration_sec')} / "
                    f"{value('settling_dwell_sec')} s)"
                )
            lines.append(f"Feedback receive age {number(receive_age)} s (not sensor age)")
            lines.append(
                f"Absolute mechanical work {number(total_energy, 2)} J | "
                f"absolute mechanical power {number(total_power, 2)} W (not electrical)"
            )
        return '\n'.join(lines)

    def format_research_overlay_text(self) -> str:
        return f"© {datetime.now().year} Louisiana State University. Research use."

    def publish_robot_metrics_overlay_callback(self) -> None:
        text = self.format_robot_metrics_overlay_text()
        # Explicit wrapping keeps long validity reasons and multi-robot rows
        # inside the overlay; size height from displayed lines, not robot count.
        lines = [part for line in text.splitlines()
                 for part in (textwrap.wrap(line, width=128) or [''])] or ['']
        text = '\n'.join(lines)
        longest_line = max(len(line) for line in lines)
        msg = OverlayText()
        msg.action = OverlayText.ADD
        msg.text_size = 14.0
        char_width = msg.text_size * 0.92
        msg.width = min(1800, max(900, int(longest_line * char_width) + 96))
        msg.height = max(200, int(len(lines) * msg.text_size * 1.6) + 48)
        msg.horizontal_distance = 28
        msg.vertical_distance = 170
        msg.horizontal_alignment = OverlayText.RIGHT
        msg.vertical_alignment = OverlayText.TOP
        msg.bg_color.a = 0.45
        msg.line_width = 2
        msg.font = 'DejaVu Sans Mono'
        msg.fg_color.r = 1.0
        msg.fg_color.g = 0.9
        msg.fg_color.b = 0.2
        msg.fg_color.a = 0.95
        msg.text = text
        self.robot_metrics_overlay_pub.publish(msg)

    def publish_research_overlay_callback(self) -> None:
        msg = String()
        msg.data = self.format_research_overlay_text()
        self.research_overlay_pub.publish(msg)

    def _dynamic_joint_states_cb(self, msg: DynamicJointState) -> None:
        for robot in self.robots:
            robot.listener_callback(msg)

    def _mocap_pose_cb(self, msg: PoseStamped) -> None:
        for robot in self.robots:
            robot._mocap_pose_cb(msg)

    def task_vehicle_bounds(self):
        # Keep commanded endpoints inside the tracking allowance. This is a
        # coordinate-domain allowance only; obstacle clearance is never relaxed.
        bounds = np.asarray(self.fcl_world.env_xyz_bounds, float).reshape(3, 2).copy()
        bounds[:, 0] += self.task_boundary_tracking_tolerance
        bounds[:, 1] -= self.task_boundary_tracking_tolerance
        return bounds

    def _fresh_planner_world(self, robot_prefix):
        """One fail-closed world refresh boundary for reference admission."""
        if getattr(self, 'scene_transition', False):
            raise ValueError('environment transition in progress')
        if self.fcl_update_rate <= 0 or not self.fcl_world.update_from_tf(self.tf_buffer, rclpy.time.Time()):
            raise ValueError('collision monitoring/frames unavailable')
        return PlannerWorld(fcl_world=self.fcl_world, dynamic_world=self.dynamic_world,
                            robot_prefix=robot_prefix)

    def validate_task_vehicle_motion(self, start, goal, robot_prefix):
        self._fresh_planner_world(robot_prefix).require_clear_segment(
            start, goal, start_bounds_tolerance=self.task_boundary_tracking_tolerance)

    def _validate_vehicle_reference(self, robot, generator):
        """Validate the installed complete reference, including its braking curve.

        PlannerWorld owns the clearance certificate and captures one constant-
        twist obstacle snapshot. Preview callbacks never advance execution.
        """
        world = self._fresh_planner_world(robot.prefix)
        bounds = np.asarray(self.fcl_world.env_xyz_bounds, dtype=float).reshape(3, 2)
        if not np.isfinite(bounds).all() or np.any(bounds[:, 0] >= bounds[:, 1]):
            raise ValueError('trajectory environment bounds unavailable')
        initial = np.asarray(generator.preview_position(0.), dtype=float).reshape(3)
        world.planning_start(initial, bounds, self.task_boundary_tracking_tolerance)
        sampler = getattr(generator, 'reference_sampler', None)
        bound_provider = getattr(sampler if sampler is not None else generator, 'position_bounds', None)
        if not callable(bound_provider):
            raise ValueError('trajectory continuous position bounds unavailable')
        extent = np.asarray(bound_provider(), dtype=float)
        if (extent.shape != (3, 2) or not np.isfinite(extent).all()
                or np.any(extent[:, 0] > extent[:, 1])):
            raise ValueError('trajectory continuous position bounds invalid')
        # Preserve only the captured, checked boundary connector allowance.
        # The complete continuous curve may not travel farther out than it.
        lower, upper = np.minimum(bounds[:, 0], initial), np.maximum(bounds[:, 1], initial)
        if np.any(extent[:, 0] < lower-1e-9) or np.any(extent[:, 1] > upper+1e-9):
            raise ValueError('trajectory exits environment bounds beyond the captured start')
        world.require_clear_timed_trajectory(generator.preview_samples(sample_dt=.1),
            max_speed=generator.speed_bound(), sample_at_time=generator.preview_position,
            safety_margin=.01)


    def fcl_update_callback(self):
        self.fcl_world.update_from_tf(self.tf_buffer, rclpy.time.Time())

    def set_robot_selected(self, robot_k):
        for r in self.robots:
            if r.k_robot == robot_k:
                if getattr(self, "robot_selected", None) is r:
                    return
                self.robot_selected = r
                self._targets_for_robot(r)
                self.node.get_logger().info(f"Robot {self.selected_robot.prefix} selected for planning.")
                self._set_camera_frame_for_robot(self.selected_robot)
                self._notify_state_changed(r)
                return
        self.node.get_logger().error(f"No robot with k_robot={robot_k}")
        raise ValueError(f"No robot with k_robot={robot_k}")

    def _set_camera_frame_for_robot(self, robot: Robot) -> None:
        self._pending_camera_robot = robot
        if self._try_set_camera_frame_for_robot(robot):
            self._pending_camera_robot = None

    def _retry_pending_camera_selection(self) -> None:
        robot = self._pending_camera_robot
        if robot is None:
            return
        if self._try_set_camera_frame_for_robot(robot):
            self._pending_camera_robot = None

    def _try_set_camera_frame_for_robot(self, robot: Robot) -> bool:
        robot_has_sim_camera = robot.prefix != "robot_real_" or not self.use_vehicle_hardware
        if self.camera_source == "mixed":
            return self._set_sim_camera_selected_robot(robot)
        if self.camera_source == "sim" and robot_has_sim_camera:
            return self._set_sim_camera_selected_robot(robot)

        if self.use_vehicle_hardware and self.camera_source != "sim" and robot.prefix != "robot_real_":
            self.node.get_logger().debug(
                "Camera frame update skipped for simulated robot because the active camera stream is the real vehicle camera."
            )
            return True

        if not self.camera_parameters_client.service_is_ready():
            self.node.get_logger().debug(
                "Camera frame update skipped because /gstreamer_camera_node/set_parameters is not ready."
            )
            return False

        frame_id = f"{robot.prefix}camera_link"
        request = SetParameters.Request()
        request.parameters = [
            Parameter(
                name="frame_id",
                value=ParameterValue(
                    type=ParameterType.PARAMETER_STRING,
                    string_value=frame_id,
                ),
            )
        ]
        future = self.camera_parameters_client.call_async(request)

        def _log_camera_frame_result(done_future):
            try:
                response = done_future.result()
            except Exception as exc:
                self.node.get_logger().warn(f"Camera frame update failed for {robot.prefix}: {exc}")
                return
            if not response.results or not response.results[0].successful:
                reason = response.results[0].reason if response.results else "empty response"
                self.node.get_logger().warn(f"Camera frame update rejected for {robot.prefix}: {reason}")

        future.add_done_callback(_log_camera_frame_result)
        return True

    def _set_sim_camera_selected_robot(self, robot: Robot) -> bool:
        if not self.sim_camera_parameters_client.service_is_ready():
            self.node.get_logger().debug(
                "Sim camera selection skipped because /sim_camera_renderer_node/set_parameters is not ready."
            )
            return False

        request = SetParameters.Request()
        request.parameters = [
            Parameter(
                name="selected_prefix",
                value=ParameterValue(
                    type=ParameterType.PARAMETER_STRING,
                    string_value=robot.prefix,
                ),
            )
        ]
        future = self.sim_camera_parameters_client.call_async(request)

        def _log_sim_camera_result(done_future):
            try:
                response = done_future.result()
            except Exception as exc:
                self.node.get_logger().warn(f"Sim camera selection failed for {robot.prefix}: {exc}")
                return
            if not response.results or not response.results[0].successful:
                reason = response.results[0].reason if response.results else "empty response"
                self.node.get_logger().warn(f"Sim camera selection rejected for {robot.prefix}: {reason}")

        future.add_done_callback(_log_sim_camera_result)
        return True
    
    def target_vehicle_in_world_tf_timer_callback(self):
        stamp_now = self.node.get_clock().now().to_msg()
        vehicle_target_t = geometry.get_broadcast_tf(stamp=stamp_now,
                                                           pose=self.target_vehicle_pose,
                                                             parent_frame=self.world_frame,
                                                               child_frame=self.vehicle_target_frame)
        self.tf_broadcaster.sendTransform(vehicle_target_t)

    def selected_marker_view_tf_timer_callback(self):
        """Keep RViz's marker view on the selected control-space goal."""
        robot = self.robot_selected
        if robot is None:
            return
        pose = (self.target_world_endeffector_pose if robot.task_based_controller
                else self.target_vehicle_pose)
        marker_view_t = geometry.get_broadcast_tf(
            stamp=self.node.get_clock().now().to_msg(), pose=pose,
            parent_frame=self.world_frame, child_frame='selected_marker_view_frame')
        self.tf_broadcaster.sendTransform(marker_view_t)

    def target_arm_base_tf_timer_callback(self):
        stamp_now = self.node.get_clock().now().to_msg()
        arm_base_t = geometry.get_broadcast_tf(stamp=stamp_now,
                                                    pose=self.arm_base_wrt_vehicle_center_Pose,
                                                      parent_frame=self.vehicle_target_frame,
                                                        child_frame=self.arm_base_target_frame)
        self.tf_broadcaster.sendTransform(arm_base_t)

    def target_endeffector_in_world_tf_timer_callback(self):
        if self.target_world_endeffector_pose is None:
            return
        stamp_now = self.node.get_clock().now().to_msg()
        endeffector_t = geometry.get_broadcast_tf(
            stamp=stamp_now,
            pose=self.target_world_endeffector_pose,
            parent_frame=self.world_frame,
            child_frame=self.world_endeffector_target_frame,
        )
        self.tf_broadcaster.sendTransform(endeffector_t)

    def vehicle_target_cloud_timer_callback(self):
        # Geometry and its zero timestamp are fixed; the target TF moves it.
        workspace, vehicle, empty = self._target_cloud_messages
        # RViz retains the last cloud when publication stops. Explicitly clear
        # vehicle-target previews in task mode, including for new subscribers.
        task_mode = (self.selected_robot.task_based_controller
                     or getattr(self, 'scene_transition', False))
        if self.taskspace_pc_publisher_.get_subscription_count() > 0:
            self.taskspace_pc_publisher_.publish(empty if task_mode else workspace)
        if self.rov_pc_publisher_.get_subscription_count() > 0:
            self.rov_pc_publisher_.publish(empty if task_mode else vehicle)

    def _validate_arm_base_target(self, target_arm_base_endeffector_pose: Pose) -> None:
        mount = self.arm_base_wrt_vehicle_center_Pose
        q = mount.orientation
        xyz = Rotation.from_quat([q.x, q.y, q.z, q.w]).apply([
            target_arm_base_endeffector_pose.position.x,
            target_arm_base_endeffector_pose.position.y,
            target_arm_base_endeffector_pose.position.z]) + np.array([
                mount.position.x, mount.position.y, mount.position.z])
        if not np.isfinite(xyz).all():
            raise ValueError('nonfinite arm target')
        # The sampled convex envelope is only an inexpensive preliminary screen.
        # Bounded IK still validates reachability before committing the target.
        if np.all(self.vehicle_body_hull.equations[:, :-1] @ xyz
                  + self.vehicle_body_hull.equations[:, -1] <= 0.):
            raise ValueError('arm target intersects vehicle body approximation')
        if np.any(self.workspace_hull.equations[:, :-1] @ xyz
                  + self.workspace_hull.equations[:, -1] > self.workspace_tolerance_m):
            raise ValueError('arm target outside sampled reachable workspace')

    def initialise_target_Poses(self):
        for name in ('target_vehicle_pose','target_arm_base_endeffector_pose','target_world_endeffector_pose'):
            pose=Pose()
            pose.orientation.w=1.
            setattr(self,name,pose)

    def reset_selected_robot_targets(self):
        self.initialise_target_Poses()
        self.selected_robot._arm_target_initialized = False
        self.node.get_logger().info(
            f"Reset planner and marker targets for {self.selected_robot.prefix}."
        )

    def plan_vehicle_trajectory(self, robot=None):
        robot = self.selected_robot if robot is None else robot
        if robot.control_mode in (ControlMode.REPLAY, ControlMode.REPLAY_SETTLE):
            robot.abrupt_planner_stop()
            self.node.get_logger().warn(
                f"Planner request ignored for {robot.prefix}; CmdReplay is active."
            )
            return False
        robot.set_control_mode(ControlMode.PLANNER)
        # A fresh vehicle plan is XYZ+yaw, even if the mode-switch hold retained tilt.
        ok, _ = self.set_vehicle_target(robot, self.get_robot_targets(robot)[0])
        if not ok:
            return False
        goal_pose = self.get_robot_targets(robot)[0]
        return robot.plan_vehicle_trajectory_action(
            goal_pose=goal_pose,
            time_limit=1.0,
            robot_collision_radius=float(self.fcl_world.vehicle_radius),
        )

    def _dispatch_vehicle_waypoint_if_ready(
        self,
        robot: Robot,
        mission: VehicleWaypointMission,
    ) -> bool:
        if not mission.executing:
            return False
        if robot.control_mode != ControlMode.PLANNER:
            mission.stop()
            return False
        if mission.active_index is not None:
            self.node.get_logger().debug(
                f"Waypoint dispatch skipped for {robot.prefix}; waypoint {mission.active_index + 1} is already active."
            )
            return False
        if robot.sim_reset_hold or robot.task_based_controller:
            reason = "simulation is held after reset" if robot.sim_reset_hold else "robot is in task-based controller mode"
            self.node.get_logger().info(
                f"Waypoint dispatch blocked for {robot.prefix}: {reason}.",
                throttle_duration_sec=1.0,
            )
            return False
        if (robot.planner_action_client.busy
                    or getattr(robot, "_planning_settle_timer", None) is not None
                    or getattr(robot, "_motion_calculation", None) is not None):
            self.node.get_logger().info(
                f"Waypoint dispatch blocked for {robot.prefix}: planner action is still busy.",
                throttle_duration_sec=1.0,
            )
            return False
        if robot.vehicle_cart_traj is not None and robot.vehicle_cart_traj.active:
            self.node.get_logger().info(
                f"Waypoint dispatch blocked for {robot.prefix}: vehicle trajectory is still active.",
                throttle_duration_sec=1.0,
            )
            return False

        goal_pose = mission.current_waypoint()
        if goal_pose is None:
            mission.stop()
            self.node.get_logger().warn(
                f"Waypoint dispatch stopped for {robot.prefix}: no current waypoint is available."
            )
            return False

        robot.set_control_mode(ControlMode.PLANNER)
        sent = robot.plan_vehicle_trajectory_action(
            goal_pose=goal_pose,
            time_limit=1.0,
            robot_collision_radius=float(self.fcl_world.vehicle_radius),
        )
        if sent:
            mission.mark_planning()
            assert mission.active_index is not None
            self.node.get_logger().info(
                f"Dispatched vehicle waypoint {mission.active_index + 1}/{len(mission.waypoints)} for {robot.prefix}."
            )
            return True

        mission.stop()
        self.node.get_logger().warn(f"Failed to dispatch vehicle waypoint mission for {robot.prefix}.")
        return False

    def _robot_waypoint_tracking_metrics(self, robot: Robot, goal_pose: Pose) -> dict | None:
        pose_now = robot._pose_from_state_in_frame(self.world_frame)
        if pose_now is None:
            return None

        distance_m = pose_position_distance(pose_now, goal_pose)
        state = robot.get_state()
        ned_vel = np.asarray(state.get("ned_vel", []), dtype=float).reshape(-1)
        # Missing/nonfinite feedback is not evidence that a waypoint was reached.
        if ned_vel.size < 3 or not np.all(np.isfinite(ned_vel)) or not np.isfinite(distance_m):
            return None
        linear_speed_mps = float(np.linalg.norm(ned_vel[:3]))
        def yaw(pose):
            q = pose.orientation
            return Rotation.from_quat([q.x, q.y, q.z, q.w]).as_euler('xyz')[2]
        try:
            yaw_error = yaw(goal_pose) - yaw(pose_now)
            if str(getattr(robot, 'vehicle_path_yaw_mode', 'path_heading')).strip().lower() == 'hold':
                yaw_error = float(robot.pose_command[5]) - float(state['pose'][5])
        except (ValueError, IndexError, KeyError):
            return None
        if not np.isfinite(yaw_error):
            return None
        yaw_error = abs(float(np.arctan2(np.sin(yaw_error), np.cos(yaw_error))))
        return {
            "distance_m": distance_m,
            "linear_speed_mps": linear_speed_mps,
            "yaw_error_rad": yaw_error,
        }

    def _has_robot_reached_vehicle_waypoint(
        self,
        robot: Robot,
        goal_pose: Pose,
        *,
        position_tolerance_m: float,
        yaw_tolerance_rad: float,
        speed_tolerance_mps: float,
    ) -> tuple[bool, dict | None]:
        metrics = self._robot_waypoint_tracking_metrics(robot, goal_pose)
        if metrics is None:
            return False, None

        reached = (
            metrics["distance_m"] <= float(position_tolerance_m)
            and metrics["yaw_error_rad"] <= float(yaw_tolerance_rad)
            and metrics["linear_speed_mps"] <= float(speed_tolerance_mps)
        )
        return reached, metrics

    def vehicle_waypoint_execution_callback(self) -> None:
        if getattr(self, "scene_transition", False):
            return
        for robot in self.robots:
            mission = self.vehicle_waypoint_missions[robot.k_robot]
            if not mission.executing:
                continue
            if robot.control_mode != ControlMode.PLANNER:
                mission.stop()
                continue
            if robot.sim_reset_hold:
                mission.stop()
                continue

            if mission.active_index is None:
                self._dispatch_vehicle_waypoint_if_ready(robot, mission)
                continue

            goal_pose = mission.active_waypoint()
            if goal_pose is None:
                mission.stop()
                continue

            goal_reached_by_state, tracking_metrics = self._has_robot_reached_vehicle_waypoint(
                robot,
                goal_pose,
                position_tolerance_m=mission.position_tolerance_m,
                yaw_tolerance_rad=mission.yaw_tolerance_rad,
                speed_tolerance_mps=mission.speed_tolerance_mps,
            )

            if (robot.planner_action_client.busy
                    or getattr(robot, "_planning_settle_timer", None) is not None
                    or getattr(robot, "_motion_calculation", None) is not None):
                continue

            trajectory = robot.vehicle_cart_traj
            owns_reference = (robot.final_goal_map_ned_6 is not None
                              and robot._accept_planner_results
                              and robot.planner is not None
                              and robot.planner.planned_result is not None
                              and robot.planner.planned_result.get('is_success', False))
            translation_finished = (owns_reference and trajectory is not None
                                    and trajectory.last_result == TrajectoryResult.Finished)
            if owns_reference and trajectory is not None and not translation_finished and trajectory.active:
                # Being within the position tolerance at launch must not cancel
                # a short trajectory before it reaches its requested endpoint.
                mission.mark_tracking()
                continue
            if translation_finished and not goal_reached_by_state:
                mission.mark_tracking()
                continue

            if translation_finished and goal_reached_by_state:
                if robot.vehicle_cart_traj is not None:
                    robot.vehicle_cart_traj.active = False
                reached_index = mission.active_index
                has_more = mission.advance()
                self.node.get_logger().info(
                    f"Reached vehicle waypoint {reached_index + 1}/{len(mission.waypoints)} for {robot.prefix}."
                )
                if has_more:
                    self._dispatch_vehicle_waypoint_if_ready(robot, mission)
                else:
                    self.node.get_logger().info(f"Completed vehicle waypoint mission for {robot.prefix}.")
            else:
                mission.stop()
                robot.stop_vehicle_plan_with_feedback_hold()
                if tracking_metrics is not None:
                    self.node.get_logger().warn(
                        f"Vehicle waypoint mission stopped for {robot.prefix}; "
                        f"planner/trajectory ended before the waypoint was reached "
                        f"(pos_err={tracking_metrics['distance_m']:.3f} m, "
                        f"pos_tol={mission.position_tolerance_m:.3f} m, "
                        f"speed={tracking_metrics['linear_speed_mps']:.3f} m/s, "
                        f"yaw_error={tracking_metrics['yaw_error_rad']:.3f} rad)."
                    )
                else:
                    self.node.get_logger().warn(
                        f"Vehicle waypoint mission stopped for {robot.prefix}; planner/trajectory ended before the waypoint was reached."
                    )

    def vehicle_waypoint_viz_callback(self) -> None:
        if self.robot_selected is None:
            return
        stamp_now = self.node.get_clock().now().to_msg()
        selected_robot = self.selected_robot
        for robot in self.robots:
            viz = self.vehicle_waypoint_viz[robot.k_robot]
            if robot.k_robot != selected_robot.k_robot:
                viz.clear(stamp_now, self.world_frame)
                continue
            mission = self.vehicle_waypoint_missions[robot.k_robot]
            viz.update(
                stamp=stamp_now,
                frame_id=self.world_frame,
                waypoints=mission.waypoints,
                active_index=mission.active_display_index(),
            )

    def initialize_arm_target_from_feedback(self):
        """Seed the selected arm marker once; initialization is not an IK request."""
        robot = self.robot_selected
        if robot is None or getattr(robot, '_arm_target_initialized', False):
            return
        if getattr(self, 'scene_transition', False):
            return
        gate = getattr(robot, 'execution_gate', None)
        if gate is None or not gate.ready():
            return
        state = robot.get_state()
        joints = np.asarray(state['q'], dtype=float)[:4]
        if joints.shape != (4,) or not np.isfinite(joints).all():
            return
        try:
            local = np.asarray(robot.fk_eval(joints, np.zeros(6), np.zeros(6),
                ARM_DEFAULTS.tipOffset)[-1], dtype=float).ravel()
            if local.shape != (7,) or not np.isfinite(local).all():
                raise ValueError('invalid measured arm FK')
            marker = PoseX.from_pose(xyz=local[:3], rot=local[3:],
                rot_rep='quat_wxyz', frame='NWU').get_pose_as_Pose_msg()
        except (ValueError, RuntimeError) as error:
            self.node.get_logger().warn(f'Arm target initialization pending: {error}',
                                       throttle_duration_sec=2.)
            return
        self.target_arm_base_endeffector_pose = marker
        robot._arm_target_initialized = True
        # The marker reflects feedback. It must not replace a teleop/task command.
        if robot.control_mode == ControlMode.PLANNER and not robot.task_based_controller:
            robot.arm.q_command = joints.tolist()
            robot.arm.dq_command = [0.] * 4
            robot.arm.ddq_command = [0.] * 4
            robot._arm_feedback_hold = True
        notify = getattr(self, 'on_targets_reset', None)
        if notify is not None:
            notify()

    def plan_task_trajectory(self, robot=None):
        robot = self.selected_robot if robot is None else robot
        if robot.sim_reset_hold:
            self.node.get_logger().warn(
                f'Task trajectory request ignored for {robot.prefix}; simulation is held after reset.')
            return False
        if not robot.task_based_controller or robot.task_pose_in_world is None:
            return False
        try:
            if getattr(robot, '_whole_body_configuration', None) is not None:
                from simlab.whole_body_execution import plan
                return plan(self, robot)
            target, revision = self.capture_task_target(robot)
            return bool(robot.solve_inverse_kinematics_wrt_world_frame(target,
                target_admission=lambda: self.admit_task_target(robot, revision)))
        except (ValueError, RuntimeError) as error:
            self.node.get_logger().warning(f'Task planning rejected; previous reference retained: {error}')
            return False
