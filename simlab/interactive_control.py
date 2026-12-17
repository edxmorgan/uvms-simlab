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
import json
from pathlib import Path
from ament_index_python.packages import get_package_share_directory
from rclpy.qos import QoSProfile, DurabilityPolicy
from ros2_control_blue_reach_5.srv import EnvironmentScene
from std_msgs.msg import String
import copy
import subprocess
import sys

from rclpy.node import Node
from simlab.shutdown import run_node
from simlab.process_lifecycle import ResourceLease
from rclpy.executors import ExternalShutdownException
from simlab.uvms_backend import UVMSBackendCore
from visualization_msgs.msg import InteractiveMarkerControl, InteractiveMarkerFeedback
from interactive_markers.interactive_marker_server import InteractiveMarkerServer
from interactive_markers.menu_handler import MenuHandler
from simlab.utils import interactive_markers as marker_util
import numpy as np
from simlab.controller_profiles import ARM_DEFAULTS
from simlab.utils.frames import PoseX
from simlab.robot import Robot

class TargetMarkerServer(InteractiveMarkerServer):
    """Keep the local drag authoritative until the accepted pose is committed."""

    def __init__(self, node, namespace):
        self._pose_feedback_marker = None
        self._drag_clients = {}
        self._deferred_marker_updates = set()
        super().__init__(node, namespace, feedback_sub_qos=QoSProfile(depth=10))

    def processFeedback(self, feedback):
        name = feedback.marker_name
        if name not in ('uv_marker', 'arm_base_task_marker'):
            return super().processFeedback(feedback)

        if feedback.event_type == InteractiveMarkerFeedback.MOUSE_DOWN:
            super().processFeedback(feedback)
            marker = self.marker_contexts.get(name)
            if marker is not None and marker.last_client_id == feedback.client_id:
                self._drag_clients[name] = feedback.client_id
            return

        if (feedback.event_type == InteractiveMarkerFeedback.MOUSE_UP
                and self._drag_clients.get(name) == feedback.client_id):
            del self._drag_clients[name]
            if name in self._deferred_marker_updates:
                self._deferred_marker_updates.remove(name)
                self._process_without_pose_echo(feedback)
                marker = self.get(name)
                if marker is not None:
                    self.insert(marker)
                    self.applyChanges()
                return

        if feedback.event_type == InteractiveMarkerFeedback.POSE_UPDATE:
            return self._process_without_pose_echo(feedback)
        return super().processFeedback(feedback)

    def _process_without_pose_echo(self, feedback):
        self._pose_feedback_marker = feedback.marker_name
        try:
            return super().processFeedback(feedback)
        finally:
            self._pose_feedback_marker = None

    def publish(self, update):
        for name in update.erases:
            self._drag_clients.pop(name, None)
            self._deferred_marker_updates.discard(name)
        # Menu and state refreshes can coincide with a drag. Defer full marker
        # updates as well as pose echoes so neither can overwrite the gesture.
        self._deferred_marker_updates.update(
            marker.name for marker in update.markers if marker.name in self._drag_clients)
        update.markers = [marker for marker in update.markers if marker.name not in self._drag_clients]
        update.poses = [pose for pose in update.poses
                        if pose.name != self._pose_feedback_marker and pose.name not in self._drag_clients]
        super().publish(update)


class SceneMenu:
    def __init__(self, node, menu, server):
        self.node = node; self.menu = menu; self.server = server
        self.client = node.create_client(EnvironmentScene, '/environment_scene/command')
        parent = menu.insert('Environment')
        share = Path(get_package_share_directory('ros2_control_blue_reach_5'))
        names = ['default'] + sorted(p.parent.name for p in (share/'scenes').glob('*/world.xacro'))
        self.handles = {}
        for name in names:
            label = 'Terrain' if name == 'default' else name
            handle = menu.insert(label, parent=parent, callback=lambda _,n=name:self.request('switch',n))
            menu.setCheckState(handle, MenuHandler.UNCHECKED); self.handles[name] = handle
        self.subscription = node.create_subscription(String, '/environment_scene/status', self.status,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))

    def request(self, command, scene=''):
        if not self.client.service_is_ready():
            self.node.get_logger().warning('Scene manager unavailable; relaunch with the updated simulator')
            return
        future = self.client.call_async(EnvironmentScene.Request(command=command, scene=scene))
        def finished(f):
            try:
                result = f.result()
                if result.success:
                    self.node.get_logger().info(result.message)
                else:
                    self.node.get_logger().warning(result.message)
            except Exception as exc:
                self.node.get_logger().error(f'Scene request failed: {exc}')
        future.add_done_callback(finished)

    def status(self, msg):
        try:
            status = json.loads(msg.data)
            for name, handle in self.handles.items():
                checked = status['state'] == 'ready' and name == status['scene']
                self.menu.setCheckState(handle, MenuHandler.CHECKED if checked else MenuHandler.UNCHECKED)
            self.menu.reApply(self.server); self.server.applyChanges()
            scene = status['scene'] if status['state'] == 'ready' else status.get('target_scene', status['scene'])
            self.node.get_logger().info(f"Environment: {status['state']} — {scene} {status.get('error', '')}")
        except (KeyError, ValueError) as exc:
            self.node.get_logger().warning(f'Invalid scene status: {exc}')


class InteractiveControlsNode(Node):
    def __init__(self):
        super().__init__('uvms_interactive_controls',
                         automatically_declare_parameters_from_overrides=True)
        self._destroyed = False
        self.uvms_backend = None
        self._resource_lease = None
        try:
            if not self.context.ok():
                raise ExternalShutdownException()
            # Target TF frame IDs and cloud topics are shared across robots and
            # namespaces. One frontend owns them within each ROS domain.
            self._resource_lease = ResourceLease(
                f'interactive-domain-{self.context.get_domain_id()}')
            self._initialize()
            if not self.context.ok():
                raise ExternalShutdownException()
        except BaseException as error:
            try:
                self.destroy_node()
            except BaseException as cleanup_error:
                error.add_note(f'Controller initialization cleanup failed: {cleanup_error}')
            raise

    def _initialize(self):
        urdf_string = self.get_parameter('robot_description').get_parameter_value().string_value
        self.world_frame = str(self.get_parameter_or('world_frame', 'world').value)
        self.vehicle_target_frame = "vehicle_marker_frame"
        self.arm_base_target_frame = "arm_base_marker_frame"
        self.world_endeffector_target_frame = "world_endeffector_marker_frame"

        # Arm base pose wrt vehicle center
        self.arm_base_wrt_vehicle_center_Pose = PoseX.from_pose(
                xyz=ARM_DEFAULTS.base_T0_new[0:3],
                rot=ARM_DEFAULTS.base_T0_new[3:6],
                rot_rep="euler_xyz",
                frame="NWU").get_pose_as_Pose_msg()
        

        self.uvms_backend: UVMSBackendCore = UVMSBackendCore(self, urdf_string,
                                                              self.arm_base_wrt_vehicle_center_Pose,
                                                              self.vehicle_target_frame, self.arm_base_target_frame, 
                                                              self.world_frame,
                                                              self.world_endeffector_target_frame, ARM_DEFAULTS)
        from simlab.environment_scene import attach_backend
        attach_backend(self.uvms_backend)
        # Create marker server, menu handler
        self.server = TargetMarkerServer(self, "uvms_interactive_controls")
        from simlab.obstacle_editor import ObstacleEditor
        self.obstacle_editor = ObstacleEditor(self, self.server, self.world_frame)

        self.menu_handler = MenuHandler()
        self.execute_handle = self.menu_handler.insert(
            "Plan & Execute",
            callback=self.plan_execute,
        )
        self.stop_execution_handle = self.menu_handler.insert(
            "Stop Execution", callback=lambda feedback: self.uvms_backend.stop_selected_execution())
        robot_select_menu_handle = self.menu_handler.insert("Robots", callback=self.noop_menu_callback)
        waypoints_parent = self.menu_handler.insert("Waypoints", callback=self.noop_menu_callback)
        path_planner_root = self.menu_handler.insert("Path Planner", callback=self.noop_menu_callback)
        task_planner_root = self.menu_handler.insert("Task Planner", callback=self.noop_menu_callback)
        csv_playback_root = self.menu_handler.insert("Cmd Replay", callback=self.noop_menu_callback)
        self.dynamics_profile_root = self.menu_handler.insert("Dynamics Profile", callback=self.noop_menu_callback)
        recording_root = self.menu_handler.insert("Data Recording", callback=self.noop_menu_callback)
        from simlab.rviz_capture import RecordingMenu
        self.recording_menu = RecordingMenu(self, self.menu_handler, self.server, recording_root,
                                                self.uvms_backend)
        self.reset_manager_parent = self.menu_handler.insert("Reset Manager", callback=self.noop_menu_callback)
        robot_control_parent = self.menu_handler.insert("Robot Control", callback=self.noop_menu_callback)
        grasper_root = self.menu_handler.insert(
            "Grasper", parent=robot_control_parent, callback=self.noop_menu_callback)
        sensor_noise_root = self.menu_handler.insert("Sensor noise (sim)", parent=robot_control_parent)
        self.sensor_noise_menu_map = {
            self.menu_handler.insert(label, parent=sensor_noise_root, callback=self.set_sensor_noise): enabled
            for label, enabled in (("On", True), ("Off", False))
        }
        self._sensor_noise_menu_state = None
        self.scene_menu = SceneMenu(self, self.menu_handler, self.server)
        self.obstacle_marker_handle = self.menu_handler.insert(
            "Obstacle marker", callback=self.toggle_obstacle_marker)
        self.menu_handler.setCheckState(self.obstacle_marker_handle, MenuHandler.UNCHECKED)

        self.add_vehicle_waypoint_handle = self.menu_handler.insert(
            "Add",
            parent=waypoints_parent,
            callback=self.add_vehicle_waypoint,
        )
        self.delete_vehicle_waypoint_parent_handle = self.menu_handler.insert(
            "Delete",
            parent=waypoints_parent,
            callback=self.noop_menu_callback,
        )
        self.delete_vehicle_waypoint_handles = []
        self.delete_vehicle_waypoint_menu_map = {}
        self.clear_vehicle_waypoints_handle = self.menu_handler.insert(
            "Clear",
            parent=waypoints_parent,
            callback=self.clear_vehicle_waypoints,
        )
        self.stop_vehicle_waypoints_handle = self.menu_handler.insert(
            "Stop",
            parent=waypoints_parent,
            callback=self.stop_vehicle_waypoints,
        )
        self.reset_sim_handle = self.menu_handler.insert(
            "Reset",
            parent=self.reset_manager_parent,
            callback=self.reset_simulation,
        )
        self.release_sim_handle = self.menu_handler.insert(
            "Release",
            parent=self.reset_manager_parent,
            callback=self.release_simulation,
        )
        self.start_recording_handle = self.menu_handler.insert(
            "Start MCAP",
            parent=recording_root,
            callback=self.start_mcap_recording,
        )
        self.stop_recording_handle = self.menu_handler.insert(
            "Stop MCAP",
            parent=recording_root,
            callback=self.stop_mcap_recording,
        )

        self.control_space_menu_map = {}
        self.axis_menu_map = {}
        self.grasp_menu_map = {}
        self.controller_menu_map = {}
        self.planner_menu_map = {}
        self.task_planner_menu_map = {}
        self.csv_profile_menu_map = {}
        self.dynamics_profile_menu_map = {}

        control_space_names = []
        controller_names = []
        planner_names = []
        replay_profile_names = []
        dynamics_profile_names = []
        for robot in self.uvms_backend.robots:
            for cs_name in robot.list_control_spaces():
                if cs_name not in control_space_names:
                    control_space_names.append(cs_name)

            for controller_name in robot.list_controllers():
                if controller_name not in controller_names:
                    controller_names.append(controller_name)

            for planner_name in robot.list_planners():
                if planner_name not in planner_names:
                    planner_names.append(planner_name)

            cmd_replay_controller = robot.controller_instance("CmdReplay")
            if cmd_replay_controller is not None and hasattr(cmd_replay_controller, "list_profiles"):
                for profile_name in cmd_replay_controller.list_profiles():
                    if profile_name not in replay_profile_names:
                        replay_profile_names.append(profile_name)

            if "real" not in robot.prefix:
                for profile_name in robot.list_dynamics_profiles():
                    if profile_name not in dynamics_profile_names:
                        dynamics_profile_names.append(profile_name)

        for path_planner_name in planner_names:
            path_planner_handle = self.menu_handler.insert(
                f"{path_planner_name}",
                parent=path_planner_root,
                callback=self.switch_planner_type,
            )
            self.planner_menu_map[path_planner_handle] = path_planner_name
            self.menu_handler.setCheckState(path_planner_handle, MenuHandler.UNCHECKED)

        for label, name in (('Endpoint IK', 'endpoint'),
                            ('WholeBodyRRTConnect', 'WholeBodyRRTConnect')):
            handle = self.menu_handler.insert(label, parent=task_planner_root,
                                              callback=self.switch_task_planner_type)
            self.task_planner_menu_map[handle] = name
            self.menu_handler.setCheckState(handle, MenuHandler.UNCHECKED)

        self.replay_recording_handle = self.menu_handler.insert(
            "Record Replay (MCAP)", parent=csv_playback_root,
            callback=self.toggle_replay_recording)
        self.menu_handler.setCheckState(self.replay_recording_handle, MenuHandler.UNCHECKED)

        self.csv_profiles_parent = self.menu_handler.insert(
            "Profiles",
            parent=csv_playback_root,
            callback=self.noop_menu_callback,
        )
        for profile_name in replay_profile_names:
            profile_handle = self.menu_handler.insert(
                profile_name,
                parent=self.csv_profiles_parent,
                callback=self.switch_csv_playback_profile,
            )
            self.csv_profile_menu_map[profile_handle] = profile_name
            self.menu_handler.setCheckState(profile_handle, MenuHandler.UNCHECKED)

        self.csv_reset_handle = self.menu_handler.insert(
            "Reset Robot + Playback",
            parent=csv_playback_root,
            callback=self.reset_csv_playback,
        )
        self.csv_stop_handle = self.menu_handler.insert(
            "Stop",
            parent=csv_playback_root,
            callback=self.stop_csv_playback,
        )
        for profile_name in dynamics_profile_names:
            profile_handle = self.menu_handler.insert(
                profile_name,
                parent=self.dynamics_profile_root,
                callback=self.switch_dynamics_profile,
            )
            self.dynamics_profile_menu_map[profile_handle] = profile_name
            self.menu_handler.setCheckState(profile_handle, MenuHandler.UNCHECKED)

        cs_parent = self.menu_handler.insert(
            "Control Space",
            parent=robot_control_parent,
            callback=self.noop_menu_callback,
        )
        for cs_name in control_space_names:
            mid = self.menu_handler.insert(
                cs_name,
                parent=cs_parent,
                callback=self.switch_control_space_type,
            )
            self.control_space_menu_map[mid] = cs_name
            self.menu_handler.setCheckState(mid, MenuHandler.UNCHECKED)

        controller_parent = self.menu_handler.insert(
            "Controller",
            parent=robot_control_parent,
            callback=self.noop_menu_callback,
        )
        self.menu_handler.insert('Tune controller…', parent=controller_parent,
                                 callback=self.open_controller_tuning)
        for controller_name in controller_names:
            controller_handle = self.menu_handler.insert(
                f"{controller_name}",
                parent=controller_parent,
                callback=self.switch_controller_type,
            )
            self.controller_menu_map[controller_handle] = controller_name
            self.menu_handler.setCheckState(controller_handle, MenuHandler.UNCHECKED)

        ik_settings_parent = self.menu_handler.insert(
            "IK Settings",
            parent=robot_control_parent,
            callback=self.noop_menu_callback,
        )
        self.align_vehicle_heading_handle = self.menu_handler.insert(
            'Align heading', parent=ik_settings_parent, callback=self.toggle_ik_align_vehicle_heading)
        self.menu_handler.setCheckState(self.align_vehicle_heading_handle, MenuHandler.UNCHECKED)
        x_axis_align_target_task_space_handle = self.menu_handler.insert(
            'x-axis align',
            parent=ik_settings_parent,
            callback=self.toggle_endeffector_axis_align
        )
        y_axis_align_target_task_space_handle = self.menu_handler.insert(
            'y-axis align',
            parent=ik_settings_parent,
            callback=self.toggle_endeffector_axis_align
        )
        z_axis_align_target_task_space_handle = self.menu_handler.insert(
            'z-axis align',
            parent=ik_settings_parent,
            callback=self.toggle_endeffector_axis_align
        )
        align_tool_axis_handle = self.menu_handler.insert(
            'align arm with base',
            parent=ik_settings_parent,
            callback=self.toggle_align_with_base_weight,
        )
        self.axis_menu_map[x_axis_align_target_task_space_handle] = np.array([1, 0, 0], dtype=int)
        self.axis_menu_map[y_axis_align_target_task_space_handle] = np.array([0, 1, 0], dtype=int)
        self.axis_menu_map[z_axis_align_target_task_space_handle] = np.array([0, 0, 1], dtype=int)
        self.axis_menu_map[align_tool_axis_handle] = None
        self.menu_handler.setCheckState(x_axis_align_target_task_space_handle, MenuHandler.UNCHECKED)
        self.menu_handler.setCheckState(y_axis_align_target_task_space_handle, MenuHandler.UNCHECKED)
        self.menu_handler.setCheckState(z_axis_align_target_task_space_handle, MenuHandler.CHECKED)
        self.menu_handler.setCheckState(align_tool_axis_handle, MenuHandler.CHECKED)
        for robot in self.uvms_backend.robots:
            robot.ik_tool_axis = np.array([0, 0, 1], dtype=int)
            robot.ik_base_align_w = 1

        self.open_grasper_handle = self.menu_handler.insert('Open', parent=grasper_root, callback=self.grasper_callback)
        self.close_grasper_handle = self.menu_handler.insert('Close', parent=grasper_root, callback=self.grasper_callback)
        self.grasp_menu_map[self.open_grasper_handle] = 'open'
        self.grasp_menu_map[self.close_grasper_handle] = 'close'
        self.menu_handler.setCheckState(self.open_grasper_handle, MenuHandler.UNCHECKED)
        self.menu_handler.setCheckState(self.close_grasper_handle, MenuHandler.CHECKED)

        for robot in self.uvms_backend.robots:
            robot_handle = self.menu_handler.insert(
                f"{robot.prefix}",
                parent=robot_select_menu_handle,
                callback=self.switch_robot_in_use,
            )
            robot.user_id = robot_handle

            self.menu_handler.setCheckState(robot_handle,
                                             MenuHandler.CHECKED if self.uvms_backend.robot_selected.k_robot == robot.k_robot else MenuHandler.UNCHECKED)

        # Create markers
        self.uv_marker = marker_util.make_UVMS_Dof_Marker(
            name='uv_marker',
            description='interactive marker for controlling vehicle',
            frame_id=self.uvms_backend.world_frame,
            control_frame='uv',
            fixed=False,
            interaction_mode=InteractiveMarkerControl.MOVE_ROTATE_3D,
            initial_pose=self.uvms_backend.target_vehicle_pose,
            scale=1.0,
            arm_base_pose=self.arm_base_wrt_vehicle_center_Pose,
            show_6dof=True,
            ignore_dof=['roll','pitch']
        )

        self.arm_base_task_marker = marker_util.make_UVMS_Dof_Marker(
            name='arm_base_task_marker',
            description='interactive marker for controlling endeffector wrt arm base mounted on vehicle',
            frame_id=self.arm_base_target_frame,
            control_frame='arm_base_task',
            fixed=False,
            interaction_mode=InteractiveMarkerControl.MOVE_ROTATE_3D,
            initial_pose=self.uvms_backend.target_arm_base_endeffector_pose,
            scale=0.2,
            show_6dof=True,
            ignore_dof=[]
        )
        self._arm_full_controls = copy.deepcopy(self.arm_base_task_marker.controls)
        # Vehicle dragging changes translation; the separate yaw handle changes heading.
        self.uv_marker.controls[0].interaction_mode = InteractiveMarkerControl.MOVE_3D
        # Initial application of menu and markers
        self._apply_joint_control_mode(robot = self.uvms_backend.robot_selected)
        self._refresh_robot_menu_state(self.uvms_backend.robot_selected.k_robot)
        self.uvms_backend.on_targets_reset = self._sync_reset_target_markers
        self._sync_reset_target_markers()
        self._sensor_noise_menu_timer = self.create_timer(0.5, self._refresh_sensor_noise_menu)
        self._refresh_vehicle_waypoint_delete_menu()

    def _sync_reset_target_markers(self):
        """Render backend-owned targets and menus without changing motion."""
        backend = self.uvms_backend
        robot = backend.robot_selected
        if robot is None:
            return
        view = (robot.k_robot, robot.control_space)
        if getattr(self, '_backend_marker_view', None) != view:
            if robot.task_based_controller:
                self._apply_task_control_mode(robot, abort_motion=False)
            else:
                self._apply_joint_control_mode(robot, abort_motion=False)
            self._backend_marker_view = view
        self._refresh_robot_menu_state(robot.k_robot)
        self._set_selected_robot_menu_state(robot, self.arm_base_task_marker.name)
        self._set_mcap_recording_menu_state(backend.mcap_recording_active)
        self.recording_menu.update()
        backend.target_vehicle_in_world_tf_timer_callback()
        backend.target_arm_base_tf_timer_callback()
        backend.target_endeffector_in_world_tf_timer_callback()
        self.uv_marker.pose = copy.deepcopy(backend.target_vehicle_pose)
        self.arm_base_task_marker.pose = copy.deepcopy(
            backend.target_world_endeffector_pose if backend.robot_selected.task_based_controller
            else backend.target_arm_base_endeffector_pose)
        # setPose updates only inserted markers; vehicle is absent in task mode.
        self.server.setPose(self.uv_marker.name, self.uv_marker.pose)
        self.server.setPose(self.arm_base_task_marker.name, self.arm_base_task_marker.pose)
        self.server.applyChanges()
        self._refresh_vehicle_waypoint_delete_menu()

    def set_sensor_noise(self, feedback: InteractiveMarkerFeedback):
        self.uvms_backend.robot_selected.set_sensor_noise(
            self.sensor_noise_menu_map[feedback.menu_entry_id])

    def _refresh_sensor_noise_menu(self):
        robot = self.uvms_backend.robot_selected
        enabled = getattr(robot, "sensor_noise_enabled", None)
        state = (robot.k_robot, enabled)
        if state == self._sensor_noise_menu_state:
            return
        self._sensor_noise_menu_state = state
        for handle, choice in self.sensor_noise_menu_map.items():
            self.menu_handler.setCheckState(handle, MenuHandler.CHECKED
                                           if enabled is choice else MenuHandler.UNCHECKED)
        self.menu_handler.reApply(self.server)
        self.server.applyChanges()

    def _refresh_task_planner_menu(self):
        selected = self.uvms_backend.task_planner_status(self.uvms_backend.robot_selected)['name']
        for handle, name in self.task_planner_menu_map.items():
            self.menu_handler.setCheckState(handle, MenuHandler.CHECKED
                                           if selected == name else MenuHandler.UNCHECKED)

    def reset_simulation(self, feedback: InteractiveMarkerFeedback):
        if self.uvms_backend.reset_selected_simulation():
            self._refresh_vehicle_waypoint_delete_menu()

    def release_simulation(self, feedback: InteractiveMarkerFeedback):
        self.uvms_backend.release_selected_simulation()

    def plan_execute(self, feedback: InteractiveMarkerFeedback):
        if self.uvms_backend.plan_execute_selected() and not self.uvms_backend.robot_selected.task_based_controller:
            self.uv_marker.pose = copy.deepcopy(self.uvms_backend.target_vehicle_pose)
            self.server.setPose(self.uv_marker.name, self.uv_marker.pose)
            self.server.applyChanges()

    def add_vehicle_waypoint(self, feedback: InteractiveMarkerFeedback):
        ok, message = self.uvms_backend.add_vehicle_waypoint_for_robot(self.uvms_backend.robot_selected)
        if not ok:
            self.get_logger().warn(message)
            return
        self._refresh_vehicle_waypoint_delete_menu()

    def delete_vehicle_waypoint(self, feedback: InteractiveMarkerFeedback):
        robot_k, waypoint_index = self.delete_vehicle_waypoint_menu_map.get(
            feedback.menu_entry_id,
            (None, None),
        )
        if robot_k is None or waypoint_index is None:
            self.get_logger().warn(
                f"No waypoint is associated with menu entry id {feedback.menu_entry_id}."
            )
            return
        if not self.uvms_backend.remove_vehicle_waypoint_for_robot(robot_k, waypoint_index):
            return
        self._refresh_vehicle_waypoint_delete_menu()

    def clear_vehicle_waypoints(self, feedback: InteractiveMarkerFeedback):
        self.uvms_backend.clear_selected_vehicle_waypoints()
        self._refresh_vehicle_waypoint_delete_menu()

    def stop_vehicle_waypoints(self, feedback: InteractiveMarkerFeedback):
        self.uvms_backend.stop_selected_vehicle_waypoints()

    def _refresh_robot_menu_state(self, selected_k_robot: int) -> None:
        selected_robot = self.uvms_backend.robot_selected
        self._refresh_task_planner_menu()
        self._refresh_replay_recording_menu()
        for mid, control_space_name in self.control_space_menu_map.items():
            self.menu_handler.setCheckState(
                mid,
                MenuHandler.CHECKED if selected_robot.control_space == control_space_name else MenuHandler.UNCHECKED,
            )

        for mid, controller_name in self.controller_menu_map.items():
            self.menu_handler.setCheckState(
                mid,
                MenuHandler.CHECKED if selected_robot.controller_name == controller_name else MenuHandler.UNCHECKED,
            )

        for mid, planner_name in self.planner_menu_map.items():
            self.menu_handler.setCheckState(
                mid,
                MenuHandler.CHECKED if selected_robot.planner_name == planner_name else MenuHandler.UNCHECKED,
            )

        cmd_replay_controller = selected_robot.controller_instance("CmdReplay")
        selected_profile = (
            getattr(cmd_replay_controller, "profile_name", None)
            if cmd_replay_controller is not None
            else None
        )
        for mid, profile_name in self.csv_profile_menu_map.items():
            self.menu_handler.setCheckState(
                mid,
                MenuHandler.CHECKED if selected_profile == profile_name else MenuHandler.UNCHECKED,
            )

        active_dynamics_profile = getattr(selected_robot, "active_dynamics_profile", "")
        for mid, profile_name in self.dynamics_profile_menu_map.items():
            self.menu_handler.setCheckState(
                mid,
                MenuHandler.CHECKED if active_dynamics_profile == profile_name else MenuHandler.UNCHECKED,
            )

        self.menu_handler.setCheckState(self.align_vehicle_heading_handle, MenuHandler.CHECKED
            if selected_robot.ik_align_vehicle_heading else MenuHandler.UNCHECKED)
        for mid, axis in self.axis_menu_map.items():
            checked = (selected_robot.ik_base_align_w > 0 if axis is None
                       else np.array_equal(selected_robot.ik_tool_axis, axis))
            self.menu_handler.setCheckState(mid, MenuHandler.CHECKED if checked else MenuHandler.UNCHECKED)
        for mid, action in self.grasp_menu_map.items():
            endpoint = (selected_robot.arm.grasper_open_position if action == 'open'
                        else selected_robot.arm.grasper_closed_position)
            self.menu_handler.setCheckState(mid, MenuHandler.CHECKED
                if np.isclose(selected_robot.arm.grasp_command, endpoint) else MenuHandler.UNCHECKED)

        del selected_k_robot
        self.menu_handler.reApply(self.server)
        self.server.applyChanges()

    def _refresh_vehicle_waypoint_delete_menu(self) -> None:
        mission = self.uvms_backend.selected_vehicle_waypoint_mission()
        robot = self.uvms_backend.robot_selected
        signature = (robot.k_robot, tuple(
            (pose.position.x, pose.position.y, pose.position.z,
             pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w)
            for pose in mission.waypoints))
        if signature == getattr(self, '_vehicle_waypoint_menu_signature', None):
            return
        self._vehicle_waypoint_menu_signature = signature
        for handle in self.delete_vehicle_waypoint_handles:
            self.menu_handler.setVisible(handle, False)
        self.delete_vehicle_waypoint_handles = []
        self.delete_vehicle_waypoint_menu_map = {}

        for idx, pose in enumerate(mission.waypoints):
            handle = self.menu_handler.insert(
                f"Waypoint {idx + 1} [{pose.position.x:.2f}, {pose.position.y:.2f}, {pose.position.z:.2f}]",
                parent=self.delete_vehicle_waypoint_parent_handle,
                callback=self.delete_vehicle_waypoint,
            )
            self.delete_vehicle_waypoint_handles.append(handle)
            self.delete_vehicle_waypoint_menu_map[handle] = (robot.k_robot, idx)

        self.menu_handler.reApply(self.server)
        self.server.applyChanges()

    def noop_menu_callback(self, feedback: InteractiveMarkerFeedback):
        return

    def toggle_obstacle_marker(self, feedback: InteractiveMarkerFeedback):
        self.obstacle_editor.set_visible(not self.obstacle_editor.visible)
        self.menu_handler.setCheckState(
            self.obstacle_marker_handle,
            MenuHandler.CHECKED if self.obstacle_editor.visible else MenuHandler.UNCHECKED,
        )
        self.menu_handler.reApply(self.server)
        self.server.applyChanges()

    def _set_mcap_recording_menu_state(self, active: bool) -> None:
        self.menu_handler.setCheckState(self.start_recording_handle, MenuHandler.NO_CHECKBOX)
        self.menu_handler.setCheckState(self.stop_recording_handle, MenuHandler.NO_CHECKBOX)
        recording = self.uvms_backend.recording
        self.menu_handler.setVisible(self.start_recording_handle, not active and not recording.active)
        self.menu_handler.setVisible(self.stop_recording_handle,
            recording.mode == 'mcap' and recording.state.value in ('recording', 'cleanup_required'))
        self.menu_handler.reApply(self.server)
        self.server.applyChanges()

    def start_mcap_recording(self, feedback: InteractiveMarkerFeedback):
        del feedback
        self.uvms_backend.start_mcap_recording()

    def stop_mcap_recording(self, feedback: InteractiveMarkerFeedback):
        del feedback
        self.uvms_backend.stop_mcap_recording()

    # switch to robot i
    def switch_robot_in_use(self, feedback: InteractiveMarkerFeedback):
        selected_robot = None
        for robot in self.uvms_backend.robots:
            if robot.user_id == feedback.menu_entry_id:
                selected_robot = robot
                break

        if selected_robot is None:
            self.get_logger().error(
                f"No robot is associated with menu entry id {feedback.menu_entry_id}."
            )
            return

        self._set_selected_robot_menu_state(selected_robot, feedback.marker_name)
        self.configure_selected_robot(selected_robot)

    def _set_selected_robot_menu_state(self, selected_robot: Robot, marker_name: str) -> None:
        for robot in self.uvms_backend.robots:
            state = MenuHandler.CHECKED if robot.k_robot == selected_robot.k_robot else MenuHandler.UNCHECKED
            self.menu_handler.setCheckState(robot.user_id, state)

        self.menu_handler.apply(self.server, marker_name)
        self.server.applyChanges()

    def configure_selected_robot(self, selected_robot: Robot):
        ok, message = self.uvms_backend.select_robot(selected_robot.k_robot)
        if not ok:
            self.get_logger().warn(message)
            return
    def _clear_markers(self) -> None:
        # erase by name, not by object
        self.server.erase(self.uv_marker.name)
        self.server.erase(self.arm_base_task_marker.name)
        self.server.applyChanges()

    def _ensure_menu_control(self, marker) -> None:
        if any(control.interaction_mode == InteractiveMarkerControl.MENU for control in marker.controls):
            return
        marker.controls.append(marker_util.make_menu_control())

    def _configure_arm_marker_mode(self, task_mode):
        controls = copy.deepcopy(self._arm_full_controls)
        if not task_mode:
            controls = [c for c in controls if c.interaction_mode != InteractiveMarkerControl.ROTATE_AXIS]
            controls[0].interaction_mode = InteractiveMarkerControl.MOVE_3D
        self.arm_base_task_marker.controls = controls
        self.arm_base_task_marker.description = ('End-effector pose target' if task_mode
            else 'Arm position target (orientation unconstrained)')

    def _apply_joint_control_mode(self, robot:Robot, abort_motion=True) -> None:
        if robot != self.uvms_backend.robot_selected:
            return
        if abort_motion:
            robot.planner.planned_result = None
        self._clear_markers()

        # uv marker (vehicle)
        self.uv_marker.pose = copy.deepcopy(self.uvms_backend.target_vehicle_pose)
        self.server.insert(self.uv_marker)
        self.server.setCallback(self.uv_marker.name, self.vehicle_marker_processFeedback)

        # Joint mode uses position-only arm IK; do not offer ignored rotation controls.
        self._configure_arm_marker_mode(False)
        self.arm_base_task_marker.header.frame_id = self.uvms_backend.arm_base_target_frame
        self.arm_base_task_marker.pose = copy.deepcopy(self.uvms_backend.target_arm_base_endeffector_pose)
        self.server.insert(self.arm_base_task_marker)
        self.server.setCallback(self.arm_base_task_marker.name, self.arm_base_task_marker_processFeedback)

        # attach menu control to the marker before applyChanges
        self._ensure_menu_control(self.uv_marker)
        self.server.insert(self.uv_marker)  # re-insert so server sees updated controls

        self.menu_handler.apply(self.server, self.uv_marker.name)
        self.menu_handler.apply(self.server, self.arm_base_task_marker.name)
        
        self.server.applyChanges()

        self.get_logger().info("Switched to JOINT space control.")


    def _apply_task_control_mode(self, robot:Robot, abort_motion=True) -> None:
        if robot != self.uvms_backend.robot_selected:
            return
        if abort_motion:
            robot.planner.planned_result = None
        self._clear_markers()
        self._configure_arm_marker_mode(True)
        self.arm_base_task_marker.header.frame_id = self.uvms_backend.world_frame
        self.arm_base_task_marker.pose = copy.deepcopy(self.uvms_backend.target_world_endeffector_pose)

        self.server.insert(self.arm_base_task_marker)
        self.server.setCallback(self.arm_base_task_marker.name, self.world_task_marker_processFeedback)

        self._ensure_menu_control(self.arm_base_task_marker)
        self.server.insert(self.arm_base_task_marker)  # re-insert to update controls

        self.menu_handler.apply(self.server, self.arm_base_task_marker.name)
        self.server.applyChanges()

    def switch_controller_type(self, feedback: InteractiveMarkerFeedback):
        robot = self.uvms_backend.robot_selected
        controller_name = self.controller_menu_map.get(feedback.menu_entry_id)

        ok, message = self.uvms_backend.set_robot_controller(robot, controller_name)
        if not ok:
            self.get_logger().warn(message)
            return

        # update checkmarks
        for mid, candidate_controller in self.controller_menu_map.items():
            self.menu_handler.setCheckState(mid, 
                                            MenuHandler.CHECKED if candidate_controller == controller_name else MenuHandler.UNCHECKED)
        self.menu_handler.apply(self.server, feedback.marker_name)
        self.server.applyChanges()

    def switch_planner_type(self, feedback: InteractiveMarkerFeedback):
        robot = self.uvms_backend.robot_selected
        planner_name = self.planner_menu_map.get(feedback.menu_entry_id)

        ok, message = self.uvms_backend.set_robot_planner(robot, planner_name)
        if not ok:
            self.get_logger().warn(message)
            return
        # update checkmarks
        for mid, candidate_planner in self.planner_menu_map.items():
            self.menu_handler.setCheckState(mid, 
                                            MenuHandler.CHECKED if candidate_planner == planner_name else MenuHandler.UNCHECKED)
        self.menu_handler.apply(self.server, feedback.marker_name)
        self.server.applyChanges()

    def switch_task_planner_type(self, feedback: InteractiveMarkerFeedback):
        robot = self.uvms_backend.robot_selected
        name = self.task_planner_menu_map.get(feedback.menu_entry_id)
        ok, message = self.uvms_backend.set_robot_task_planner(robot, name)
        if not ok:
            self.get_logger().warn(message)
            return
        self.get_logger().info(message)
        self._refresh_task_planner_menu()
        self.menu_handler.reApply(self.server)
        self.server.applyChanges()

    def switch_dynamics_profile(self, feedback: InteractiveMarkerFeedback):
        robot = self.uvms_backend.robot_selected
        profile_name = self.dynamics_profile_menu_map.get(feedback.menu_entry_id)

        ok, message = self.uvms_backend.set_robot_dynamics_profile(robot, profile_name)
        if not ok:
            self.get_logger().warn(message)

    def stop_csv_playback(self, feedback: InteractiveMarkerFeedback):
        robot = self.uvms_backend.robot_selected
        ok, message = self.uvms_backend.stop_replay(robot)
        if ok:
            self.get_logger().info(message)
        else:
            self.get_logger().warn(message)

    def _refresh_replay_recording_menu(self):
        enabled = self.uvms_backend.replay_recording_enabled(self.uvms_backend.robot_selected)
        self.menu_handler.setCheckState(self.replay_recording_handle,
            MenuHandler.CHECKED if enabled else MenuHandler.UNCHECKED)

    def toggle_replay_recording(self, feedback: InteractiveMarkerFeedback):
        robot = self.uvms_backend.robot_selected
        enabled = self.uvms_backend.replay_recording_enabled(robot)
        ok, message = self.uvms_backend.set_replay_recording(robot, not enabled)
        if not ok:
            self.get_logger().warn(message)
        self._refresh_replay_recording_menu()
        self.menu_handler.reApply(self.server)
        self.server.applyChanges()

    def switch_csv_playback_profile(self, feedback: InteractiveMarkerFeedback):
        robot = self.uvms_backend.robot_selected
        profile_name = self.csv_profile_menu_map.get(feedback.menu_entry_id)
        ok, message = self.uvms_backend.select_replay_profile(robot, profile_name)
        if not ok:
            self.get_logger().warn(message)
            return

        self._refresh_replay_recording_menu()
        for mid, candidate_profile in self.csv_profile_menu_map.items():
            self.menu_handler.setCheckState(
                mid,
                MenuHandler.CHECKED if candidate_profile == profile_name else MenuHandler.UNCHECKED,
            )
        self.menu_handler.apply(self.server, feedback.marker_name)
        self.server.applyChanges()
        self.get_logger().info(message)

    def reset_csv_playback(self, feedback: InteractiveMarkerFeedback):
        robot = self.uvms_backend.robot_selected
        ok, message = self.uvms_backend.start_replay(robot)
        if ok:
            self.get_logger().info(message)
        else:
            self.get_logger().warn(message)

    def grasper_callback(self, feedback: InteractiveMarkerFeedback):
        robot = self.uvms_backend.robot_selected
        grasp_state_name = self.grasp_menu_map.get(feedback.menu_entry_id)

        if grasp_state_name in ['open','close']:
            ok, message = self.uvms_backend.command_grasper(robot, grasp_state_name)
            if not ok:
                self.get_logger().warn(message)
                return

            for mid, gsn in self.grasp_menu_map.items():
                self.menu_handler.setCheckState(mid, 
                                                MenuHandler.CHECKED if feedback.menu_entry_id == mid else MenuHandler.UNCHECKED)
            self.menu_handler.apply(self.server, feedback.marker_name)
            self.server.applyChanges()

    def switch_control_space_type(self, feedback: InteractiveMarkerFeedback):
        robot = self.uvms_backend.robot_selected
        control_space_name = self.control_space_menu_map.get(feedback.menu_entry_id)

        ok, message = self.uvms_backend.set_robot_control_space(robot, control_space_name)
        if not ok:
            self.get_logger().warn(message)
            return

        for mid, candidate_control_space in self.control_space_menu_map.items():
            self.menu_handler.setCheckState(mid, 
                                            MenuHandler.CHECKED if candidate_control_space == control_space_name else MenuHandler.UNCHECKED)

        # The backend notification may replace the marker set during the switch.
        self.menu_handler.reApply(self.server)
        self.server.applyChanges()

        self.get_logger().info(message)


    def toggle_ik_align_vehicle_heading(self, feedback: InteractiveMarkerFeedback):
        robot = self.uvms_backend.robot_selected
        ok, message = self.uvms_backend.set_robot_ik_align_vehicle_heading(robot, not robot.ik_align_vehicle_heading)
        if ok:
            self.menu_handler.setCheckState(self.align_vehicle_heading_handle, MenuHandler.CHECKED
                if robot.ik_align_vehicle_heading else MenuHandler.UNCHECKED)
            self.menu_handler.reApply(self.server)
            self.server.applyChanges()
        self.get_logger().info(message)

    def toggle_endeffector_axis_align(self, feedback: InteractiveMarkerFeedback):
        robot = self.uvms_backend.robot_selected
        lookup_axis  = self.axis_menu_map.get(feedback.menu_entry_id)

        ok, message = self.uvms_backend.set_robot_ik_tool_axis(robot, lookup_axis)
        if not ok:
            self.get_logger().warn(message)
            return

        for axis_target_handle, axis in self.axis_menu_map.items():
            if axis is None:
                continue
            self.menu_handler.setCheckState(axis_target_handle, 
                                            MenuHandler.CHECKED if feedback.menu_entry_id == axis_target_handle else MenuHandler.UNCHECKED)

        self.menu_handler.apply(self.server, feedback.marker_name)
        self.server.applyChanges()
        self.get_logger().info(message)

    def toggle_align_with_base_weight(self, feedback: InteractiveMarkerFeedback):
        robot = self.uvms_backend.robot_selected

        # Selected robot owns the setting; a stale checkbox must not invert it.
        weight = 0.0 if robot.ik_base_align_w > 0 else 1.0
        ok, message = self.uvms_backend.set_robot_ik_base_align_weight(robot, weight)
        if not ok:
            self.get_logger().warn(message)
            return
        self.menu_handler.setCheckState(feedback.menu_entry_id,
            MenuHandler.CHECKED if weight > 0 else MenuHandler.UNCHECKED)
        self.menu_handler.reApply(self.server)
        self.server.applyChanges()
        self.get_logger().info(message)

    def vehicle_marker_processFeedback(self, feedback: InteractiveMarkerFeedback):
        if feedback.event_type not in (InteractiveMarkerFeedback.POSE_UPDATE, InteractiveMarkerFeedback.MOUSE_UP):
            return
        backend = self.uvms_backend
        if feedback.pose != backend.target_vehicle_pose:
            ok, message = backend.set_vehicle_target(backend.robot_selected, feedback.pose, notify_view=False)
            if not ok:
                self.get_logger().warn(message)
        self.server.setPose(feedback.marker_name, backend.target_vehicle_pose)

    def arm_base_task_marker_processFeedback(self, feedback: InteractiveMarkerFeedback):
        if feedback.event_type not in (InteractiveMarkerFeedback.POSE_UPDATE, InteractiveMarkerFeedback.MOUSE_UP):
            return
        backend = self.uvms_backend
        if feedback.pose == backend.target_arm_base_endeffector_pose:
            if feedback.event_type == InteractiveMarkerFeedback.MOUSE_UP:
                self.server.setPose(feedback.marker_name, backend.target_arm_base_endeffector_pose)
            return

        ok, message = backend.set_task_target_arm_base(backend.robot_selected, feedback.pose, notify_view=False)
        if not ok:
            self.get_logger().warn(message, throttle_duration_sec=2.)
        if not ok or feedback.event_type == InteractiveMarkerFeedback.MOUSE_UP:
            self.server.setPose(feedback.marker_name, backend.target_arm_base_endeffector_pose)

    def world_task_marker_processFeedback(self, feedback: InteractiveMarkerFeedback):
        backend = self.uvms_backend
        if (feedback.event_type not in (InteractiveMarkerFeedback.POSE_UPDATE, InteractiveMarkerFeedback.MOUSE_UP)
                or feedback.header.frame_id != backend.world_frame):
            return
        if not getattr(backend, "scene_transition", False) and feedback.pose != backend.target_world_endeffector_pose:
            ok, message = backend.set_task_target_world(backend.robot_selected, feedback.pose, notify_view=False)
            if not ok:
                self.get_logger().warn(message)
        self.server.setPose(feedback.marker_name, backend.target_world_endeffector_pose)

    def open_controller_tuning(self, feedback):
        panel = getattr(self, '_controller_tuning_process', None)
        if panel is not None and panel.poll() is None:
            self.get_logger().info('Controller tuning is already open; select the robot in that window.')
            return
        self._controller_tuning_process = subprocess.Popen([
            sys.executable, '-m', 'simlab.controller_tuning', '--robot-index',
            str(self.uvms_backend.robot_selected.k_robot)])

    def prepare_shutdown(self, executor=None):
        backend = getattr(self, 'uvms_backend', None)
        recording = getattr(backend, 'recording', None)
        if recording is not None:
            recording.prepare_shutdown(executor=executor)

    def destroy_node(self):
        if getattr(self, '_destroyed', False):
            return
        self._destroyed = True
        try:
            panel = getattr(self, '_controller_tuning_process', None)
            if panel is not None and panel.poll() is None:
                panel.terminate()
                try:
                    panel.wait(timeout=1.)
                except subprocess.TimeoutExpired:
                    panel.kill()
                    panel.wait(timeout=1.)
        finally:
            try:
                backend, self.uvms_backend = self.uvms_backend, None
                if backend is not None:
                    backend.close()
            finally:
                try:
                    super().destroy_node()
                finally:
                    lease, self._resource_lease = getattr(self, '_resource_lease', None), None
                    if lease is not None:
                        lease.close()

def main(args=None):
    from rclpy.executors import SingleThreadedExecutor
    # Scene/configuration, action completions and reference commands share this
    # executor. A control tick cannot interleave with another owner's mutation.
    run_node(InteractiveControlsNode, args=args, executor_factory=SingleThreadedExecutor)

if __name__ == '__main__':
    main()
