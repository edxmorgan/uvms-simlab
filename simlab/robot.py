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

import json
import time
import uuid

import numpy as np
from contextlib import ExitStack, nullcontext
from simlab.disturbance_feedback import disturbance_state
from simlab.disturbance_execution import DisturbanceExecutionMonitor, DisturbanceAdmissionError
from simlab.disturbance_terminal import DisturbanceTerminalDrain, TerminalCounterError
from simlab.task_solver_diagnostics import TaskSolverDiagnostics, failure_summary
from control_msgs.msg import DynamicJointState
from scipy.spatial.transform import Rotation as R
import ament_index_python
import os
import rclpy
import casadi as ca
from nav_msgs.msg import Path
from rclpy.node import Node
from rclpy.clock import Clock, ClockType
from geometry_msgs.msg import PoseStamped, Pose
from rclpy.qos import QoSProfile, QoSHistoryPolicy
import copy
from std_msgs.msg import Float32, String
from ros2_control_blue_reach_5.srv import ResetSimUvms, SetSimCameraDynamics, SetSimDynamics
from std_srvs.srv import Trigger, SetBool
from pyPS4Controller.controller import Controller
import threading
import glob
from typing import Sequence, Dict, Callable, Any, Optional
from control_msgs.msg import DynamicInterfaceGroupValues
from std_msgs.msg import Float64MultiArray
from simlab.controller_msg import arm_effort_message, vehicle_wrench_message, vehicle_pwm_message
from simlab.controller_trace import ControllerTrace, encode as encode_controller_record
from simlab.lyapunov_diagnostics import LyapunovRecorder
from simlab.controllers import DEFAULT_CONTROLLER_CLASSES
from simlab.controllers.base import paired_control
from simlab.dynamics_profiles import (
    camera_dynamics_from_profile,
    is_valid_robot_dynamics_profile,
    list_robot_dynamics_profiles,
    load_robot_dynamics_profile,
    set_dynamics_request_from_profile,
)
from simlab.planner_markers import PathPlanner
from simlab.motion_planning.trajectory_generators import VehicleTrajectoryGeneratorTemplate
from simlab.motion_planning.kinematics.inverse.whole_body import aligned_target_rotation
from simlab.motion_planning.whole_body import endpoint_policy_settings
from simlab.motion_planning.kinematics.inverse import ik_class
from simlab.motion_planning.kinematics.forward import (
    load_forward_kinematics, tool_pose_from_sample, load_tool_geometric_jacobian,
    tool_velocity_from_sample,
)
from simlab.motion_planning.kinematics.inverse.base import (
    IKCapability, ManipulatorIKRequest, WholeBodyIKRequest, validate_pose_endpoint,
)
from simlab.controller_profiles import ARM_DEFAULTS

from simlab.utils.joint_limits import position_endpoints, velocity_limit
from simlab.controller_profiles import arm_model_configuration
from simlab.utils.frames import PoseX
from tf2_ros import TransformException, Buffer
from tf2_geometry_msgs import do_transform_pose, do_transform_vector3
from typing import Tuple
from geometry_msgs.msg import Vector3Stamped
from enum import Enum
from dataclasses import dataclass
from simlab.msg import ControllerPerformance
from simlab.reference_targets import ReferenceTargetPublisher
from simlab.reference_runtime import ExecutionClock, IssuedReference, ObserverRegistry, stamp_message
from simlab.planner_action_client import PlannerActionClient
from simlab.motion_planning.planners import visible_planner_names
from simlab.performance_metrics import ControllerPerformanceMetrics


def control_state_qos():
    # Control consumes one coherent latest state. Keeping old frames queued can
    # turn a brief busy executor into a persistent feedback delay. Recording has
    # its own subscription and retains the full published stream independently.
    return QoSProfile(history=QoSHistoryPolicy.KEEP_LAST, depth=1)


def parameter_or_default(node: Node, name: str, default):
    parameter = node.get_parameter_or(name, default)
    return getattr(parameter, "value", parameter)


def yaw_only_quat_wxyz(quat_wxyz: Sequence[float]) -> np.ndarray:
    quat = np.asarray(quat_wxyz, dtype=float).reshape(4)
    norm = float(np.linalg.norm(quat))
    if not np.isfinite(norm) or norm <= 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    quat = quat / norm
    yaw = R.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_euler("xyz", degrees=False)[2]
    quat_xyzw = R.from_euler("z", yaw).as_quat()
    return np.array([quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]], dtype=float)



class ControlSpace(str, Enum):
    JOINT_SPACE = "joint_space"
    TASK_SPACE  = "task_space"


class ControlMode(str, Enum):
    TELEOP = "teleop"
    PLANNER = "planner"
    REPLAY = "replay"
    REPLAY_SETTLE = "replay_settle"
    ARM_HOLD = "arm_hold"

@dataclass
class ControllerSpec:
    name: str
    vehicle_fn: Callable[..., Any]
    arm_fn: Callable[..., Any]

@dataclass
class PlannerSpec:
    name: str

class PS4Controller(Controller):
    def __init__(self, ros_node: Node, prefix, **kwargs):
        super().__init__(**kwargs)
        self.ros_node: Node = ros_node
        
        # mode flag: False = joint control, True = light & mount control
        self.options_mode = False

        sim_gain = 5.0
        real_gain = 5.0
        self.gain = sim_gain
        self.gain = real_gain if 'real' in prefix else sim_gain

        # Gains for different DOFs
        self.max_torque = self.gain * 2.0             # for surge/sway
        self.heave_max_torque = self.gain * 5.0         # for heave (L2/R2)
        self.orient_max_torque = self.gain * 0.8        # for roll, pitch,
        self.yaw_max_torque = self.gain * 0.4 # for yaw

    def on_share_press(self):
        # Apply mode changes on the ROS executor, not the joystick reader thread.
        with self.ros_node.controller_lock:
            self.ros_node._pending_mode_toggle = not self.ros_node._pending_mode_toggle

   # —— Options toggles between modes ——    
    def on_options_press(self):
        self.options_mode = not self.options_mode
        # if returning to joint mode, zero out any light/mount commands
        if not self.options_mode:
            self.ros_node.light_publisher_.publish(Float32(data=0.0))
            self.ros_node.mountPitch_publisher_.publish(Float32(data=0.0))

    # —— Heave (unchanged) ——    
    def on_L2_press(self, value):
        scaled = self.heave_max_torque * (value / 32767.0)
        with self.ros_node.controller_lock:
            self.ros_node.rov_z = -scaled

    def on_L2_release(self):
        with self.ros_node.controller_lock:
            self.ros_node.rov_z = 0.0

    def on_R2_press(self, value):
        scaled = self.heave_max_torque * (value / 32767.0)
        with self.ros_node.controller_lock:
            self.ros_node.rov_z = scaled

    def on_R2_release(self):
        with self.ros_node.controller_lock:
            self.ros_node.rov_z = 0.0

    # —— Surge & Sway (unchanged) ——    
    def on_L3_up(self, value):
        scaled = self.max_torque * (value / 32767.0)
        with self.ros_node.controller_lock:
            self.ros_node.rov_surge = -scaled

    def on_L3_down(self, value):
        scaled = self.max_torque * (value / 32767.0)
        with self.ros_node.controller_lock:
            self.ros_node.rov_surge = -scaled

    def on_L3_right(self, value):
        scaled = self.max_torque * (value / 32767.0)
        with self.ros_node.controller_lock:
            self.ros_node.rov_sway = scaled

    def on_L3_left(self, value):
        scaled = self.max_torque * (value / 32767.0)
        with self.ros_node.controller_lock:
            self.ros_node.rov_sway = scaled

    def on_L3_x_at_rest(self):
        with self.ros_node.controller_lock:
            self.ros_node.rov_sway = 0.0

    def on_L3_y_at_rest(self):
        with self.ros_node.controller_lock:
            self.ros_node.rov_surge = 0.0

    # —— Roll control (unchanged) ——    
    def on_R1_press(self):
        with self.ros_node.controller_lock:
            self.ros_node.rov_roll =  self.orient_max_torque

    def on_L1_press(self):
        with self.ros_node.controller_lock:
            self.ros_node.rov_roll = -self.orient_max_torque

    def on_R1_release(self):
        with self.ros_node.controller_lock:
            self.ros_node.rov_roll = 0.0

    def on_L1_release(self):
        with self.ros_node.controller_lock:
            self.ros_node.rov_roll = 0.0

    # —— Pitch & Yaw (unchanged) ——    
    def on_R3_up(self, value):
        scaled = self.orient_max_torque * (value / 32767.0)
        with self.ros_node.controller_lock:
            self.ros_node.rov_pitch = scaled

    def on_R3_down(self, value):
        scaled = self.orient_max_torque * (value / 32767.0)
        with self.ros_node.controller_lock:
            self.ros_node.rov_pitch = scaled

    def on_R3_left(self, value):
        scaled = self.yaw_max_torque * (value / 32767.0)
        with self.ros_node.controller_lock:
            self.ros_node.rov_yaw = scaled

    def on_R3_right(self, value):
        scaled = self.yaw_max_torque * (value / 32767.0)
        with self.ros_node.controller_lock:
            self.ros_node.rov_yaw = scaled

    def on_R3_x_at_rest(self):
        with self.ros_node.controller_lock:
            self.ros_node.rov_yaw = 0.0

    def on_R3_y_at_rest(self):
        with self.ros_node.controller_lock:
            self.ros_node.rov_pitch = 0.0

    # —— D‑pad Left/Right ——    
    def on_left_arrow_press(self):
        if self.options_mode:
            self.ros_node.light_publisher_.publish(Float32(data=-10.0))
        else:
            with self.ros_node.controller_lock:
                self.ros_node.jointe = -3.0

    def on_right_arrow_press(self):
        if self.options_mode:
            self.ros_node.light_publisher_.publish(Float32(data=10.0))
        else:
            with self.ros_node.controller_lock:
                self.ros_node.jointe = 3.0

    def on_left_right_arrow_release(self):
        if self.options_mode:
            self.ros_node.light_publisher_.publish(Float32(data=0.0))
        else:
            with self.ros_node.controller_lock:
                self.ros_node.jointe = 0.0

    # —— D‑pad Up/Down ——    
    def on_up_arrow_press(self):
        if self.options_mode:
            self.ros_node.mountPitch_publisher_.publish(Float32(data=-10.0))
        else:
            with self.ros_node.controller_lock:
                self.ros_node.jointd = 2.0

    def on_down_arrow_press(self):
        if self.options_mode:
            self.ros_node.mountPitch_publisher_.publish(Float32(data=10.0))
        else:
            with self.ros_node.controller_lock:
                self.ros_node.jointd = -2.0

    def on_up_down_arrow_release(self):
        if self.options_mode:
            self.ros_node.mountPitch_publisher_.publish(Float32(data=0.0))
        else:
            with self.ros_node.controller_lock:
                self.ros_node.jointd = 0.0

    # —— Manipulator buttons (unchanged) ——    
    def on_triangle_press(self):
        with self.ros_node.controller_lock:
            self.ros_node.jointc = 2.0

    def on_triangle_release(self):
        with self.ros_node.controller_lock:
            self.ros_node.jointc = 0.0

    def on_x_press(self):
        with self.ros_node.controller_lock:
            self.ros_node.jointc = -2.0

    def on_x_release(self):
        with self.ros_node.controller_lock:
            self.ros_node.jointc = 0.0

    def on_square_press(self):
        with self.ros_node.controller_lock:
            self.ros_node.jointb = 1.0

    def on_square_release(self):
        with self.ros_node.controller_lock:
            self.ros_node.jointb = 0.0

    def on_circle_press(self):
        with self.ros_node.controller_lock:
            self.ros_node.jointb = -1.0

    def on_circle_release(self):
        with self.ros_node.controller_lock:
            self.ros_node.jointb = 0.0

    def on_R3_press(self):
        with self.ros_node.controller_lock:
            self.ros_node.jointa = 1.0

    def on_R3_release(self):
        with self.ros_node.controller_lock:
            self.ros_node.jointa = 0.0

    def on_L3_press(self):
        with self.ros_node.controller_lock:
            self.ros_node.jointa = -1.0

    def on_L3_release(self):
        with self.ros_node.controller_lock:
            self.ros_node.jointa = 0.0

class Base:
    def get_interface_value(self, msg: DynamicJointState, dof_names: list, interface_names: list):
        names = msg.joint_names
        result = [
            msg.interface_values[names.index(joint_name)].values[
                msg.interface_values[names.index(joint_name)].interface_names.index(interface_name)
            ]
            for joint_name, interface_name in zip(dof_names, interface_names)
        ]
        if not np.all(np.isfinite(result)):
            raise ValueError(f"Nonfinite feedback for {list(zip(dof_names, interface_names))}")
        return result

class Axis_Interface_names:
    manipulator_position = 'position'
    manipulator_filtered_position = 'filtered_position'
    manipulator_velocity = 'velocity'
    manipulator_filtered_velocity = 'filtered_velocity'
    manipulator_estimation_acceleration = "estimated_acceleration"
    manipulator_effort = 'effort'
    
    floating_base_x = 'position_estimate.x'
    floating_base_y = 'position_estimate.y'
    floating_base_z = 'position_estimate.z'

    floating_base_roll = 'roll_estimate'
    floating_base_pitch = 'pitch_estimate'
    floating_base_yaw = 'yaw_estimate'

    floating_dx = 'velocity_estimate.x'
    floating_dy = 'velocity_estimate.y'
    floating_dz = 'velocity_estimate.z'

    floating_roll_vel = 'angular_velocity_estimate.x'
    floating_pitch_vel = 'angular_velocity_estimate.y'
    floating_yaw_vel = 'angular_velocity_estimate.z'

    floating_du = 'linear_acceleration_estimate.x'
    floating_dv = 'linear_acceleration_estimate.y'
    floating_dw = 'linear_acceleration_estimate.z'

    floating_dp = 'angular_acceleration_estimate.x'
    floating_dq = 'angular_acceleration_estimate.y'
    floating_dr = 'angular_acceleration_estimate.z'

    floating_force_x = 'force.x'
    floating_force_y = 'force.y'
    floating_force_z = 'force.z'
    floating_torque_x = 'torque.x'
    floating_torque_y = 'torque.y'
    floating_torque_z = 'torque.z'
    floating_control_power_abs = 'control_power_abs'
    floating_control_energy_abs = 'control_energy_abs'

    sim_time = 'sim_time'
    sim_period = 'sim_period'
    arm_payload_mass = 'payload.mass'
    arm_gravity = 'gravity'
    arm_control_power_abs = 'control_power_abs'
    arm_control_energy_abs = 'control_energy_abs'
    
class Manipulator(Base):
    def __init__(self, node: Node, n_joint, prefix):
        self.node = node
        self.n_joint = n_joint
        self.q = [0]*n_joint
        self.dq = [0]*n_joint
        self.ddq = [0]*n_joint
        self.sim_period = [0.0]
        self.effort = [0]*n_joint
        self.disturbance = None
        self.arm_IOs = f'{prefix}_arm_IOs'
        self.grasper_effort = [0.0]
        self.alpha_axis_a = f'{prefix}_axis_a'
        self.alpha_axis_b = f'{prefix}_axis_b'
        self.alpha_axis_c = f'{prefix}_axis_c'
        self.alpha_axis_d = f'{prefix}_axis_d'
        self.alpha_axis_e = f'{prefix}_axis_e'

        self.joints = [self.alpha_axis_e, self.alpha_axis_d, self.alpha_axis_c, self.alpha_axis_b]
        self.grasper = [self.alpha_axis_a]

        self.q_command = ARM_DEFAULTS.joint_home.tolist()
        self.dq_command = np.zeros((4,)).tolist()
        self.ddq_command = np.zeros((4,)).tolist()

        # Initialize grasper state so get_state() is safe before first update.
        self.grasper_q = [0.0]
        self.grasper_q_dot = [0.0]
        self.grasper_q_ddot = [0.0]
        self.grasper_effort = [0.0]
        self.grasper_closed_position, self.grasper_open_position = position_endpoints(
            node.get_parameter("robot_description").value, self.alpha_axis_a)
        self.close_grasper()

    def open_grasper(self):
        self.grasp_command = self.grasper_open_position

    def close_grasper(self):
        self.grasp_command = self.grasper_closed_position

    def update_state(self, msg: DynamicJointState):
        arm_fields = next((dict(zip(values.interface_names, values.values))
                           for name, values in zip(msg.joint_names, msg.interface_values)
                           if name == getattr(self, 'arm_IOs', None)), {})
        disturbance = disturbance_state(arm_fields, msg.header.stamp, arm=True)
        q = self.get_interface_value(
            msg,
            self.joints,
            [Axis_Interface_names.manipulator_filtered_position] * 4
        )
        dq = self.get_interface_value(
            msg,
            self.joints,
            [Axis_Interface_names.manipulator_filtered_velocity] * 4
        )
        ddq = self.get_interface_value(
            msg,
            self.joints,
            [Axis_Interface_names.manipulator_estimation_acceleration] * 4
        )
        effort = self.get_interface_value(
            msg,
            self.joints,
            [Axis_Interface_names.manipulator_effort] * 4
        )
        sim_period = self.get_interface_value(
            msg,
            [self.alpha_axis_e],
            [Axis_Interface_names.sim_period]
        )
        grasper_q = self.get_interface_value(
            msg,
            self.grasper,
            [Axis_Interface_names.manipulator_filtered_position]
        )
        grasper_q_dot = self.get_interface_value(
            msg,
            self.grasper,
            [Axis_Interface_names.manipulator_filtered_velocity]
        )
        grasper_q_ddot = self.get_interface_value(
            msg,
            self.grasper,
            [Axis_Interface_names.manipulator_estimation_acceleration]
        )
        grasper_effort = self.get_interface_value(
            msg,
            self.grasper,
            [Axis_Interface_names.manipulator_effort]
        )
        self.__dict__.update(
            disturbance=disturbance,
            q=q,
            dq=dq,
            ddq=ddq,
            effort=effort,
            sim_period=sim_period,
            grasper_q=grasper_q,
            grasper_q_dot=grasper_q_dot,
            grasper_q_ddot=grasper_q_ddot,
            grasper_effort=grasper_effort,
        )

    def get_state(self) -> Dict:
        return {
            'arm_disturbance': (self.disturbance.copy()
                                if getattr(self, 'disturbance', None) is not None else None),
            'arm_effort': list(self.effort) + list(self.grasper_effort),
            'grasper_q': self.grasper_q,
            'grasper_qdot': self.grasper_q_dot,
            'grasper_qddot': self.grasper_q_ddot,
            'q':self.q,
            'dq':self.dq,
            'ddq':self.ddq,
            'dt':self.sim_period[0]
        }

class Robot(Base):
    def __init__(self, node: Node,
                 tf_buffer: Buffer,
                  k_robot, 
                  n_joint, 
                  prefix,
                  planner=None,
                  vehicle_cart_traj=None,
                  world_frame: str = "world",
                  create_subscriptions: bool = True,
                  whole_body_ik_name: str = 'whole_body_endpoint',
                  manipulator_ik_name: str = 'manipulator_position'):
        self.node = node
        self._closed = False
        self.vehicle_cart_traj = vehicle_cart_traj
        self.planning_client = None
        # Default task planning can run before an explicit planner selection.
        self._whole_body_configuration = None
        self.ps4_controller = None
        self.recording_coordinator = None
        self._replay_record_session_id = None
        self._replay_record_controller = None
        self._replay_record_pass_index = None
        try:
            self._initialize(node, tf_buffer, k_robot, n_joint, prefix, planner,
                vehicle_cart_traj, world_frame, create_subscriptions,
                whole_body_ik_name, manipulator_ik_name)
        except BaseException as error:
            try:
                self.close()
            except BaseException as cleanup_error:
                error.add_note(f'Robot initialization cleanup failed: {cleanup_error}')
            raise

    def _initialize(self, node, tf_buffer, k_robot, n_joint, prefix, planner,
                    vehicle_cart_traj, world_frame, create_subscriptions,
                    whole_body_ik_name, manipulator_ik_name):
        self.planner: PathPlanner = planner
        self.vehicle_cart_traj: VehicleTrajectoryGeneratorTemplate = vehicle_cart_traj
        self.menu_handle = None
        self.final_goal_map_ned_6 = None
        self.last_vehicle_goal_pose_world = None
        self._last_vehicle_cmd_yaw = None
        self._last_vehicle_target_yaw = None
        self._last_vehicle_cmd_yaw_step = 0.0
        self.tf_buffer = tf_buffer
        self._tf_waiting = {}
        self.task_based_controller = False
        self._arm_feedback_hold = False
        self._arm_target_initialized = False

        self.dynamics_states_sub = None
        
        # Latest mocap pose [x, y, z, qw, qx, qy, qz]
        self.mocap_latest = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]

        self.v_c = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

        self.mocap_pose_sub = None
        if create_subscriptions:
            self.dynamics_states_sub = node.create_subscription(
                    DynamicJointState,
                    'dynamic_joint_states',
                    self.listener_callback,
                    control_state_qos()
                )

            # Subscribe to the ENU, origin offset pose from MocapPathBuilder
            # Topic name must match MocapPathBuilder.mocap_pose_topic, default 'mocap_pose'
            self.mocap_pose_sub = node.create_subscription(
                PoseStamped,
                'mocap_pose',
                self._mocap_pose_cb,
                10
            )
        
        self.k_robot = k_robot
        self.user_id = None
        self.robot_name = f'uvms {prefix}: {k_robot}'
    
        package_share_directory = ament_index_python.get_package_share_directory(
                'simlab')

        vehicle_J_path = os.path.join(package_share_directory, 'model_functions/vehicle/J_uv.casadi')
        vehicle_ned2body_acc_path = os.path.join(package_share_directory, 'model_functions/vehicle/ned2body_acc.casadi')
        vehicle_ned2body_vel_path = os.path.join(package_share_directory, 'model_functions/vehicle/ned2body_vel.casadi')
        self._ik_resource_directory = package_share_directory
        # Prepare the exact task-curve decoder before actions can be accepted.
        # The factory reuses this immutable per-process source-asset cache.
        from simlab.motion_planning.trajectory_generators.task_curve import load_task_curve_assets
        load_task_curve_assets(package_share_directory)
        # Whole-body numerical solves belong to the launched PlanningEngine.
        # The control client needs the registered capability name, not another
        # unused native solver instance.
        self.endpoint_ik_name = ik_class(whole_body_ik_name, capability=IKCapability.WHOLE_BODY_POSE).registry_name
        self.manipulator_ik = ik_class(manipulator_ik_name, capability=IKCapability.MANIPULATOR_POSITION)(package_share_directory)

        self.fk_eval = load_forward_kinematics(package_share_directory)
        self.tool_jacobian = load_tool_geometric_jacobian(package_share_directory)
        # also set a class attribute fk_eval so it can be shared
        if not hasattr(Robot, "fk_eval_cls"):
            Robot.fk_eval_cls = self.fk_eval


        self.vehicle_J = ca.Function.load(vehicle_J_path)
        self.vehicle_ned2body_acc = ca.Function.load(vehicle_ned2body_acc_path)
        self.vehicle_ned2body_vel = ca.Function.load(vehicle_ned2body_vel_path)

        self.world_frame = world_frame

        self.n_joint = n_joint
        self.floating_base_IOs = f'{prefix}IOs'
        self.disturbance = None
        self.arm_IOs = f'{prefix}_arm_IOs'
        self.map_frame = f"{prefix}map" 
        self.arm = Manipulator(node, n_joint, prefix)
        description = node.get_parameter('robot_description').value
        bounds = [position_endpoints(description, name, actuator_bounds=True) for name in self.arm.joints]
        self.ik_joint_lower = np.array([b[0] for b in bounds])
        self.ik_joint_upper = np.array([b[1] for b in bounds])
        workspace_limits = np.asarray(arm_model_configuration()['joint_limits'], dtype=float)
        if (self.ik_joint_lower.shape != workspace_limits[:, 0].shape
                or np.any(self.ik_joint_lower < workspace_limits[:, 0] - 1e-12)
                or np.any(self.ik_joint_upper > workspace_limits[:, 1] + 1e-12)):
            raise ValueError(f'{prefix}: live actuator limits exceed exported workspace bounds; '
                             'regenerate the Floating-KinDyn workspace for this robot')
        self.ik_joint_velocity = np.array([velocity_limit(description, name)
                                           for name in self.arm.joints])
        self.ned_pose = [0] * 6
        self.body_vel = [0] * 6
        self.body_acc = [0] * 6
        self.ned_vel = [0] * 6
        self.body_forces = [0] * 6
        self.vehicle_control_power = 0.0
        self.vehicle_control_energy = 0.0
        self.arm_control_power = 0.0
        self.arm_control_energy = 0.0
        self.arm_payload_mass = 0.0
        self.arm_gravity = 0.0
        self.prefix = prefix
        self.status = 'inactive'
        self._feedback_fault = False
        self._last_state_received = None
        self._feedback_stop_applied = False
        self.sim_time = 0.0
        self.start_time = 0.0
        self.joint4_frame = f"{self.prefix}joint_4"
        self.pose_command = [0.0]*6
        self.body_vel_command = [0.0]*6
        self.body_acc_command = [0.0]*6
        self.performance_metrics = ControllerPerformanceMetrics()
        self.controller_trace = ControllerTrace(self.node, self.prefix)
        self.lyapunov_recorder = LyapunovRecorder(self.node, self.prefix)
        self.performance_publisher = self.node.create_publisher(
            ControllerPerformance,
            f"/{self.prefix}/performance/controller",
            10,
        )
        self.controller_instances = self.prepare_controllers()
        self.planner_action_client = PlannerActionClient(
            self.node,
            action_name="planner",
            on_result=self._on_planner_action_result,
        )
        from simlab.planning_client import PlanningClient
        self.planning_client = PlanningClient(self.node)
        self._accept_planner_results = True
        self._preserve_active_plan_on_failure = False
        self.reference_pub = ReferenceTargetPublisher(
            self.node,
            self.prefix,
            world_frame=self.world_frame,
        )
        qos_profile = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10
        )
        path_qos_profile = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=5,
        )

        self.trajectory_path_publisher = self.node.create_publisher(Path, f'/{self.prefix}robotPath', path_qos_profile)

        self.mountPitch_publisher_ = self.node.create_publisher(Float32, '/alpha/cameraMountPitch', 10)
        self.light_publisher_ = self.node.create_publisher(Float32, '/alpha/lights', 10)

        self.vehicle_effort_command_publisher = self.node.create_publisher(
            DynamicInterfaceGroupValues,
            f"vehicle_effort_controller_{prefix}/commands",
            qos_profile
        )
        self.vehicle_pwm_command_publisher = self.node.create_publisher(
            Float64MultiArray,
            f'vehicle_thrusters_pwm_controller_{prefix}/commands',
            qos_profile
        )    
        self.manipulator_effort_command_publisher = self.node.create_publisher(
            Float64MultiArray,
            f"manipulation_effort_controller_{prefix}/commands",
            qos_profile
        )
        self.reset_sim_uvms_client = self.node.create_client(
            ResetSimUvms,
            f"/{self.prefix}reset_sim_uvms",
        )
        self.set_sim_dynamics_client = self.node.create_client(
            SetSimDynamics,
            f"/{self.prefix}set_sim_uvms_dynamics",
        )
        self.camera_dynamics_client = self.node.create_client(
            SetSimCameraDynamics,
            "/sim_camera_renderer_node/set_sim_camera_dynamics",
        )
        self.release_sim_component_clients = {
            part: self.node.create_client(Trigger, f"/{self.prefix}release_sim_{part}")
            for part in ('vehicle', 'manipulator')}
        self.pause_sim_component_clients = {
            part: self.node.create_client(Trigger, f"/{self.prefix}pause_sim_{part}")
            for part in ('vehicle', 'manipulator')}
        self.sensor_noise_client = self.node.create_client(SetBool, f"/{self.prefix}set_sensor_noise")
        self.sensor_noise_enabled = None  # Only confirmed simulator telemetry sets this.
        self.active_dynamics_profile = ""

        self.control_mode = ControlMode.TELEOP
        self._planner_output_enabled = False
        self._replay_settle_controller = None
        self._replay_settle_started_sim_time = None
        self._replay_settle_config = {}
        self._replay_settle_arm_target = None
        self._replay_settle_vehicle_target = None
        self.sim_reset_hold = False
        self._replay_record_publisher = self.node.create_publisher(
            String, f'/{self.prefix}/replay/session', 100)
        self._replay_record_session_id = None
        self._replay_record_controller = None
        self._replay_record_pass_index = None
        self._replay_record_participant = None
        self._replay_record_ready = False
        self._replay_record_wait_started = None
        self.dynamic_obstacle_snapshot_provider: Callable[[], Any] | None = None
        self._replay_reset_pending = False
        self._replay_last_recorded_sim_time = None
        if not self.node.has_parameter("grasper_menu_open_effort"):
            self.node.declare_parameter("grasper_menu_open_effort", 1.0)
        if not self.node.has_parameter("grasper_menu_close_effort"):
            self.node.declare_parameter("grasper_menu_close_effort", -1.0)
        if not self.node.has_parameter("grasper_menu_effort_duration"):
            self.node.declare_parameter("grasper_menu_effort_duration", 1.0)
        self.grasper_menu_open_effort = float(self.node.get_parameter("grasper_menu_open_effort").value)
        self.grasper_menu_close_effort = float(self.node.get_parameter("grasper_menu_close_effort").value)
        self.grasper_menu_effort_duration = float(self.node.get_parameter("grasper_menu_effort_duration").value)
        self._menu_grasper_effort = 0.0
        self._menu_grasper_until_sec = 0.0

        # inverse IK tool axis and alignment weight CONFIGURATIONS
        self.ik_tool_axis = np.array([0.0, 0.0, 1.0], dtype=float)
        self.ik_base_align_w = 0.0
        self.ik_align_vehicle_heading = False
        for name, default in (('task_ik_position_tolerance', 0.01),
                              ('task_ik_orientation_tolerance', 0.05)):
            if not node.has_parameter(name):
                node.declare_parameter(name, default)
        self.ik_position_tolerance = float(node.get_parameter('task_ik_position_tolerance').value)
        self.ik_orientation_tolerance = float(node.get_parameter('task_ik_orientation_tolerance').value)
        if (not np.isfinite(self.ik_position_tolerance) or self.ik_position_tolerance <= 0 or
                not np.isfinite(self.ik_orientation_tolerance) or self.ik_orientation_tolerance <= 0):
            raise ValueError('Task IK endpoint tolerances must be finite and positive')

        self.traj_path_poses = []
        self.max_traj_pose_count = 500  # cap RViz message size
        self.path_publish_period = 0.25  # seconds between stored poses
        self._last_path_pub_time = None
        self._path_recording_enabled = True
        self.task_pose_in_world = None

        self.max_traj_vel = np.array([0.15, 0.15, 0.10], dtype=float)
        self.max_traj_acc = np.array([0.1, 0.1, 0.1], dtype=float)
        self.max_traj_jerk = np.array([0.05, 0.05, 0.05], dtype=float)
        self.vehicle_path_yaw_mode = str(
            parameter_or_default(self.node, "vehicle_path_yaw_mode", "path_heading")
        ).strip().lower()

        self.node_name = node.get_name()
        # Search for joystick device in /dev/input
        device_interface = f"/dev/input/js{self.k_robot}"
        self.has_joystick_interface = False
        joystick_device = glob.glob(device_interface)

        self.robot_path_pub_timer = self.node.create_timer(self.path_publish_period, self.publish_robot_path_callback)

        # Always visualize the plan if planner exists
        if self.planner is not None:
            self.planner_viz_timer = self.node.create_timer(1.0 / 10.0, self.planner_viz_callback)

        # one loop publishes
        # Match ros2_control: steady execution normally, ROS time with /clock.
        self._control_uses_ros_time = bool(parameter_or_default(self.node, 'use_sim_time', False))
        self.execution_clock = ExecutionClock(use_ros_time=self._control_uses_ros_time)
        self.reference_observers = ObserverRegistry()
        self._issued_reference = None
        self._reference_world_pose = None
        self._reference_stamp_ns = None
        self._control_timer_clock = (self.node.get_clock() if self._control_uses_ros_time
                                     else Clock(clock_type=ClockType.STEADY_TIME))
        self._control_tick = None
        self.control_loop_timer = self.node.create_timer(
            1.0 / 150.0, self.control_loop_callback, clock=self._control_timer_clock)

        # joystick updates memory only (no publish inside)
        self.joystick_read_timer = self.node.create_timer(1.0 / 30.0, self.joystick_read_callback)

        # Define a threshold error at which we start yaw blending.
        self.world_task_pose_timer = self.node.create_timer(1.0 / 20.0, self.world_robot_task_pose_callback)

        # ---------------- Control Space ----------------
        self.control_space = ControlSpace.JOINT_SPACE

        # ---------------- Controller registry ----------------
        self._controllers: Dict[str, ControllerSpec] = {}

        # ---------------- Planner registry ----------------
        self._planners: Dict[str, PlannerSpec] = {}

        # Active function pointers used by control loop
        self.vehicle_controller_fn = None
        self.arm_controller_fn = None
        self.controller_name = None

        for controller in self.controller_instances:
            self.register_controller(
                name=controller.registry_name,
                vehicle_fn=controller.vehicle_controller,
                arm_fn=controller.arm_controller,
            )

        # All selectable controllers are prepared before the executor starts.
        self.set_controller("PID", activate=False)

        # Active path planner
        self.planner_name = None

        for planner_name in visible_planner_names():
            self.register_planner(name=planner_name)

        self.set_planner("Bitstar")
        capabilities = json.loads(parameter_or_default(self.node, "simulated_components", "{}"))
        self.simulated_components = frozenset(capabilities.get(self.prefix, ()))
        self.execution_gate = None
        if parameter_or_default(self.node, "interactive_action_gate", False):
            from .execution_gate import ExecutionGate
            paused_prefixes = parameter_or_default(self.node, "startup_paused_robot_prefixes", None)
            startup_paused = (self.prefix in paused_prefixes.split(",") if paused_prefixes is not None
                else parameter_or_default(self.node, "sim_startup_pause", False))
            self.execution_gate = ExecutionGate(self, startup_paused,
                self.simulated_components)

        # Start external input only after all fallible model/controller setup.
        if device_interface in joystick_device:
            self.node.get_logger().info(f"Found joystick device: {device_interface}")
            self.start_joystick(device_interface)
            self.has_joystick_interface = True
        else:
            self.node.get_logger().info(f"No joystick device found for robot {self.k_robot}.")

    def prepare_controllers(self):
        """Build models and solvers before starting the control executor."""
        controllers = []
        for controller_class in DEFAULT_CONTROLLER_CLASSES:
            name = controller_class.registry_name
            started = time.perf_counter()
            self.node.get_logger().info(f"Preparing controller {name} for {self.prefix}")
            try:
                controller = controller_class(self.node, self.n_joint, self.prefix)
            except Exception as error:
                if name == 'PID':
                    raise
                self.node.get_logger().error(f"Controller {name} unavailable: {error}")
                continue
            controllers.append(controller)
            elapsed = time.perf_counter() - started
            self.node.get_logger().info(
                f"Controller {name} ready for {self.prefix}; preparation={elapsed:.3f}s")
        return controllers

    def register_controller(
                self,
                name: str,
                vehicle_fn,
                arm_fn,
            ) -> None:
        self._controllers[name] = ControllerSpec(
            name=name,
            vehicle_fn=vehicle_fn,
            arm_fn=arm_fn,
        )

    def vehicle_controller_configuration_error(self, controller) -> str:
        """Check estimator configuration before selecting a vehicle control law."""
        registry = getattr(self, 'model_registry', None)
        if (getattr(controller, 'disturbance_mode', None) in ('mean', 'aware')
                and registry is not None and registry.mode_for(self) != 'disturbance_ekf'):
            return 'This vehicle controller requires the disturbance EKF'
        return ''

    def set_controller(self, name: str, activate: bool = True) -> bool:
        # Selection only binds an already prepared controller. Model/solver
        # construction must never occupy the control executor.
        try:
            if name not in self._controllers:
                raise ValueError(f"unknown controller '{name}'")
            spec = self._controllers[name]
            next_controller = getattr(spec.arm_fn, '__self__', None)
            reason = Robot.vehicle_controller_configuration_error(self, next_controller)
            if reason:
                raise ValueError(reason)
        except Exception as error:
            self.controller_selection_error = f"Cannot select {name}: {error}"
            self.node.get_logger().warn(self.controller_selection_error)
            return False
        self.controller_selection_error = ''
        started = time.perf_counter()
        previous_name = self.controller_name
        self.node.get_logger().info(
            f"Controller switch requested for {self.prefix}: {previous_name} -> {name}")
        self._hold_after_arm_replay = False
        previous_controller = self.active_controller_instance()
        self.reset_vehicle_command_yaw_memory()
        if activate and self.control_mode == ControlMode.REPLAY_SETTLE and name != "CmdReplay":
            self.cancel_replay_settle(mark_failed=True)
            self.control_mode = ControlMode.PLANNER
        if previous_controller is not next_controller:
            metrics = getattr(self, 'performance_metrics', None)
            if metrics is not None:
                metrics.reset()
        if activate and self._controller_is_replay(next_controller):
            self.controller_name = name
            self.node.get_logger().info(
                f"Controller set to {name} for {self.prefix} (armed; start replay to publish commands)"
            )
            self._record_controller_context()
            return True
        self.vehicle_controller_fn = spec.vehicle_fn
        self.arm_controller_fn = spec.arm_fn
        self.controller_name = name
        if not activate:
            self.node.get_logger().info(f"Controller set to {name} for {self.prefix} (idle)")
            self._record_controller_context()
            return True
        if previous_controller is not next_controller and hasattr(next_controller, 'reset_controller_state'):
            next_controller.reset_controller_state()
        if self._active_controller_is_replay():
            self.set_control_mode(ControlMode.REPLAY)
        else:
            if previous_controller is not None and hasattr(previous_controller, "stop_playback"):
                previous_controller.stop_playback()
            self.set_control_mode(ControlMode.PLANNER)
        elapsed_ms = 1000.0 * (time.perf_counter() - started)
        self.node.get_logger().info(
            f"Controller set to {name} for {self.prefix}; previous={previous_name}; activation={elapsed_ms:.3f}ms")
        self._record_controller_context()
        return True

    def activate_cmd_replay_controller(self) -> bool:
        spec = self._controllers.get("CmdReplay")
        if spec is None:
            self.node.get_logger().error(f"CmdReplay controller missing for {self.prefix}.")
            return False
        self.vehicle_controller_fn = spec.vehicle_fn
        self.arm_controller_fn = spec.arm_fn
        self.controller_name = "CmdReplay"
        self.set_control_mode(ControlMode.REPLAY)
        return True

    def _record_controller_context(self):
        trace = getattr(self, 'controller_trace', None)
        if trace is not None:
            trace.context(self, self.node.get_clock().now().to_msg(), force=True)

    def active_controller_instance(self):
        return getattr(getattr(self, 'arm_controller_fn', None), "__self__", None)

    def controller_instance(self, name: str):
        spec = self._controllers.get(name)
        if spec is None:
            return None
        return getattr(spec.arm_fn, "__self__", None)

    def _controller_is_replay(self, controller) -> bool:
        return bool(controller is not None and hasattr(controller, "start_playback"))

    def _active_controller_is_replay(self) -> bool:
        return self._controller_is_replay(self.active_controller_instance())

    def _replay_is_active(self) -> bool:
        return self.control_mode in (ControlMode.REPLAY, ControlMode.REPLAY_SETTLE)

    def start_replay_controller_settle(self, replay_controller) -> None:
        feedback_controller_names = [name for name in self.list_controllers() if name != "CmdReplay"]
        if not feedback_controller_names:
            self.node.get_logger().error(f"No feedback controller available for replay settle on {self.prefix}.")
            replay_controller.mark_reset_failed()
            return

        self._replay_settle_config = replay_controller.controller_settle_config()
        requested_controller = str(self._replay_settle_config.get("controller", "PID"))
        if requested_controller in feedback_controller_names:
            settle_controller_name = requested_controller
        else:
            settle_controller_name = "PID" if "PID" in feedback_controller_names else feedback_controller_names[0]
            self.node.get_logger().warn(
                f"Replay settle controller '{requested_controller}' is not available for {self.prefix}; "
                f"using {settle_controller_name}."
            )
        spec = self._controllers[settle_controller_name]
        self.vehicle_controller_fn = spec.vehicle_fn
        self.arm_controller_fn = spec.arm_fn
        self.controller_name = settle_controller_name
        settle_controller = self.active_controller_instance()
        if settle_controller is not None and hasattr(settle_controller, "reset_controller_state"):
            settle_controller.reset_controller_state()
        self._replay_settle_controller = replay_controller
        self._replay_settle_started_sim_time = None
        self._replay_settle_arm_target = np.asarray(replay_controller.initial_manipulator_position(), dtype=float)
        self._replay_settle_vehicle_target = np.asarray(replay_controller.initial_vehicle_pose(), dtype=float)

        self.set_control_mode(ControlMode.REPLAY_SETTLE)
        if not self.authorize_motion(components=self.replay_components(replay_controller)):
            replay_controller.mark_reset_failed()
            self._clear_replay_settle()
            return
        self.arm.q_command = self._replay_settle_arm_target[:4].tolist()
        self.arm.dq_command = np.zeros((4,), dtype=float).tolist()
        self.arm.ddq_command = np.zeros((4,), dtype=float).tolist()
        self.pose_command = self._replay_settle_vehicle_target.tolist()
        self.body_vel_command = [0.0] * 6
        self.body_acc_command = [0.0] * 6
        self.node.get_logger().info(
            f"Replay controller settle started for {self.prefix} using {settle_controller_name}; "
            f"arm_pos_tol={self._replay_settle_config['position_tolerance']:.3f}, "
            f"arm_vel_tol={self._replay_settle_config['velocity_tolerance']:.3f}, "
            f"timeout={self._replay_settle_config['timeout_sec']:.1f}s."
        )

    def _clear_replay_settle(self) -> None:
        self._replay_settle_controller = None
        self._replay_settle_started_sim_time = None
        self._replay_settle_config = {}
        self._replay_settle_arm_target = None
        self._replay_settle_vehicle_target = None

    def cancel_replay_settle(self, mark_failed: bool = False) -> None:
        replay_controller = self._replay_settle_controller
        if mark_failed and replay_controller is not None and hasattr(replay_controller, "mark_reset_failed"):
            replay_controller.mark_reset_failed()
        self._clear_replay_settle()

    def _return_to_replay_after_settle_failure(self, replay_controller=None) -> None:
        spec = self._controllers.get("CmdReplay")
        if spec is not None:
            self.vehicle_controller_fn = spec.vehicle_fn
            self.arm_controller_fn = spec.arm_fn
            self.controller_name = "CmdReplay"
            self.set_control_mode(ControlMode.REPLAY)
        if replay_controller is not None and hasattr(replay_controller, "mark_reset_failed"):
            replay_controller.mark_reset_failed()

    @staticmethod
    def replay_components(controller):
        return tuple(part for part, mode in (
            ('vehicle', controller.vehicle_subsystem_mode()),
            ('manipulator', controller.manipulator_subsystem_mode()))
            if mode != 'zero_command')

    def _replay_settle_is_done(self, state: Dict) -> tuple[bool, str]:
        cfg = self._replay_settle_config
        arm_target = self._replay_settle_arm_target
        vehicle_target = self._replay_settle_vehicle_target
        if arm_target is None or vehicle_target is None:
            return False, "missing settle target"

        q = np.asarray(list(state["q"]) + list(state["grasper_q"]), dtype=float)
        dq = np.asarray(list(state["dq"]) + list(state["grasper_qdot"]), dtype=float)
        pose = np.asarray(state["pose"], dtype=float)
        body_vel = np.asarray(state["body_vel"], dtype=float)

        arm_errors = np.abs(q[:4] - arm_target[:4])
        arm_position_error = float(np.max(arm_errors))
        arm_error_index = int(np.argmax(arm_errors))
        arm_velocity = float(np.max(np.abs(dq[:4])))
        vehicle_position_error = float(np.linalg.norm(pose[:3] - vehicle_target[:3]))
        vehicle_velocity = float(np.linalg.norm(body_vel[:3]))

        components = self.replay_components(self._replay_settle_controller)
        settled = (
            ('manipulator' not in components or (
                arm_position_error <= cfg["position_tolerance"]
                and arm_velocity <= cfg["velocity_tolerance"]))
            and ('vehicle' not in components or (
                vehicle_position_error <= cfg["vehicle_position_tolerance"]
                and vehicle_velocity <= cfg["vehicle_velocity_tolerance"]))
        )
        detail = (
            f"arm_err={arm_position_error:.4f} at joint {arm_error_index}, "
            f"arm_errors={np.round(arm_errors, 4).tolist()}, arm_vel={arm_velocity:.4f}, "
            f"vehicle_err={vehicle_position_error:.4f}, vehicle_vel={vehicle_velocity:.4f}"
        )
        return settled, detail

    def list_controllers(self) -> list:
        return sorted(list(self._controllers.keys()))
    
    def register_planner(
            self,
            name: str,
            ) -> None:
        self._planners[name] = PlannerSpec(
            name=name
        )
    
    def set_planner(self, name: str) -> None:
        spec = self._planners[name]  # raises KeyError if missing, good fail-fast
        self.planner_name = spec.name
        self.node.get_logger().info(f"Planner set to {name} for {self.prefix}")

    def list_planners(self) -> list:
        return sorted(list(self._planners.keys()))

    def set_control_space(self, control_space_name: str) -> None:
        changed = getattr(self, 'control_space', None) != control_space_name
        if changed:
            self._clear_task_reference_derivatives()
            trajectory = getattr(self, 'vehicle_cart_traj', None)
            if trajectory is not None:
                trajectory.active = False
                trajectory.execution_start = None
            self._reference_plan_id = ''
            self._reference_world_pose = None
        self.control_space = control_space_name
        self.task_based_controller = (control_space_name == ControlSpace.TASK_SPACE)

    def _clear_task_reference_derivatives(self):
        Robot._clear_whole_body_motion(self)
        self.body_vel_command = [0.0] * 6
        self.body_acc_command = [0.0] * 6
        self.arm.dq_command = [0.0] * len(self.arm.q_command)
        self.arm.ddq_command = [0.0] * len(self.arm.q_command)

    def _clear_whole_body_motion(self):
        self._pending_whole_body_reference = None
        self._whole_body_motion = None

    def list_control_spaces(self) -> list:
        return [m.value for m in ControlSpace]
    
    @classmethod
    def uvms_Forward_kinematics(cls, joint_qx, base_T0, world_pose, tipOffset):
        return cls.fk_eval_cls(joint_qx, base_T0, world_pose, tipOffset)

    def manipulator_inverse_kinematics(self, target_position):
        gate = getattr(self, 'execution_gate', None)
        if gate is not None and not gate.ready():
            raise ValueError('Arm IK requires fresh feedback and active controllers')
        result = self.manipulator_ik.solve_request(ManipulatorIKRequest(
            target_position, np.asarray(self.get_state()['q'], dtype=float)[:4],
            self.ik_joint_lower, self.ik_joint_upper, ARM_DEFAULTS.tipOffset))
        if not result.success:
            raise ValueError(result.message)
        joints = np.asarray(result.joints, dtype=float)
        if (joints.shape != self.ik_joint_lower.shape or
                not np.all(np.isfinite(joints)) or
                np.any(joints < self.ik_joint_lower) or
                np.any(joints > self.ik_joint_upper)):
            raise ValueError('Arm IK solution outside actuator limits; previous target retained')
        return joints.tolist()
    
    def _mocap_pose_cb(self, msg: PoseStamped):
        p = msg.pose.position
        q = msg.pose.orientation
        # Order matches your CSV header: x, y, z, qw, qx, qy, qz
        self.mocap_latest = [float(p.x), float(p.y), float(p.z),
                            float(q.w), float(q.x), float(q.y), float(q.z)]


    def compute_errors(self):
        st = self.get_state()

        X_curr = np.asarray(st["pose"], dtype=float)          # 6D NED in map frame
        X_wp_des = np.asarray(self.pose_command, dtype=float) # 6D NED in map frame

        err_wp = X_wp_des - X_curr
        err_wp_trans = np.abs(err_wp[:3])
        err_wp_rotation = np.abs(err_wp[3:])

        # Goal error (only if goal exists)
        if self.final_goal_map_ned_6 is None:
            err_goal_trans = np.zeros(3)
            err_goal_rotation = np.zeros(3)
        else:
            X_goal_des = np.asarray(self.final_goal_map_ned_6, dtype=float)
            err_goal = X_goal_des - X_curr
            err_goal_trans = np.abs(err_goal[:3])
            err_goal_rotation = np.abs(err_goal[3:])

        q_curr = np.asarray(st["q"], dtype=float).tolist()
        q_des  = np.asarray(self.arm.q_command, dtype=float).tolist()
        err_joints = [np.abs((Xd - Xc)) for Xd, Xc in zip(q_des, q_curr)]

        return err_wp_trans, err_wp_rotation, err_joints, err_goal_trans, err_goal_rotation


    def start_joystick(self, device_interface):
        # Shared variables updated by the PS4 controller callbacks.
        self.controller_lock = threading.Lock()
        self._pending_mode_toggle = False
        self._joystick_disconnected = False
        self.rov_surge = 0.0      # Left stick horizontal (sway)
        self.rov_sway = 0.0      # Left stick vertical (surge)
        self.rov_z = 0.0      # Heave from triggers
        self.rov_roll = 0.0   # roll
        self.rov_pitch = 0.0  # Right stick vertical (pitch)
        self.rov_yaw = 0.0    # Right stick horizontal (yaw)

        self.jointe = 0.0
        self.jointd = 0.0
        self.jointc = 0.0
        self.jointb = 0.0
        self.jointa = 0.0

        # Instantiate the PS4 controller.
        # If you are not receiving analog stick events, try adjusting the event_format.
        self.ps4_controller = PS4Controller(
            ros_node=self,
            prefix=self.prefix,
            interface=device_interface,
            connecting_using_ds4drv=False,
            event_format="3Bh2b"  # Try "LhBB" if you experience mapping issues.
        )
        # Raw event dumps can flood the control process output continuously.
        self.ps4_controller.debug = False
        controller = self.ps4_controller

        # Start the PS4 controller listener in a separate (daemon) thread.
        def listen():
            try:
                controller.listen()
            finally:
                self._zero_teleop_commands()
                with self.controller_lock:
                    self._joystick_disconnected = True
                    self._pending_mode_toggle = False
        self.controller_thread = threading.Thread(target=listen, daemon=True)
        self.node.get_logger().info(f"PS4 Teleop node initialized for robot {self.k_robot} to be control with js{self.k_robot}.")
        self.controller_thread.start()


    def update_state(self, msg: DynamicJointState):
        fields = {}
        sensor_noise_enabled = None
        for name, values in zip(msg.joint_names, msg.interface_values):
            if name == self.floating_base_IOs:
                fields = dict(zip(values.interface_names, values.values))
                value = fields.get("sensor_noise_enabled")
                sensor_noise_enabled = bool(value) if value in (0.0, 1.0) else None
                break
        disturbance = disturbance_state(fields, msg.header.stamp)
        navigation_feedback = {key: fields.get('navigation.' + key) == 1.
                               for key in ('imu_valid', 'pressure_valid', 'dvl_valid', 'estimator_valid')}
        ned_pose = self.get_interface_value(
            msg,
            [self.floating_base_IOs] * 6,
            [
                Axis_Interface_names.floating_base_x,
                Axis_Interface_names.floating_base_y,
                Axis_Interface_names.floating_base_z,
                Axis_Interface_names.floating_base_roll,
                Axis_Interface_names.floating_base_pitch,
                Axis_Interface_names.floating_base_yaw
            ]
        )


        body_vel = self.get_interface_value(
            msg,
            [self.floating_base_IOs] * 6,
            [
                Axis_Interface_names.floating_dx,
                Axis_Interface_names.floating_dy,
                Axis_Interface_names.floating_dz,
                Axis_Interface_names.floating_roll_vel,
                Axis_Interface_names.floating_pitch_vel,
                Axis_Interface_names.floating_yaw_vel
            ]
        )

        body_acc = self.get_interface_value(
            msg,
            [self.floating_base_IOs] * 6,
            [
                Axis_Interface_names.floating_du,
                Axis_Interface_names.floating_dv,
                Axis_Interface_names.floating_dw,
                Axis_Interface_names.floating_dp,
                Axis_Interface_names.floating_dq,
                Axis_Interface_names.floating_dr
            ]
        )

        J_UV = self.vehicle_J(ned_pose[3:6]).full()

        ned_vel = self.to_ned_velocity(J_UV, body_vel)

        body_forces = self.get_interface_value(
            msg,
            [self.floating_base_IOs] * 6,
            [
            Axis_Interface_names.floating_force_x,
            Axis_Interface_names.floating_force_y, 
            Axis_Interface_names.floating_force_z,
            Axis_Interface_names.floating_torque_x,
            Axis_Interface_names.floating_torque_y,
            Axis_Interface_names.floating_torque_z
            ]
        )

        vehicle_control_power = self.get_interface_value(
            msg,
            [self.floating_base_IOs],
            [Axis_Interface_names.floating_control_power_abs]
        )[0]
        vehicle_control_energy = self.get_interface_value(
            msg,
            [self.floating_base_IOs],
            [Axis_Interface_names.floating_control_energy_abs]
        )[0]
        arm_control_power = self.get_interface_value(
            msg,
            [self.arm_IOs],
            [Axis_Interface_names.arm_control_power_abs]
        )[0]
        arm_control_energy = self.get_interface_value(
            msg,
            [self.arm_IOs],
            [Axis_Interface_names.arm_control_energy_abs]
        )[0]
        arm_payload_mass = self.get_interface_value(
            msg,
            [self.arm_IOs],
            [Axis_Interface_names.arm_payload_mass]
        )[0]
        arm_gravity = self.get_interface_value(
            msg,
            [self.arm_IOs],
            [Axis_Interface_names.arm_gravity]
        )[0]
   
        dynamics_sim_time = self.get_interface_value(msg,[self.floating_base_IOs],[Axis_Interface_names.sim_time])[0]
        if not np.all(np.isfinite(J_UV)) or not np.all(np.isfinite(ned_vel)):
            raise ValueError("Nonfinite vehicle velocity transform")
        self.arm.update_state(msg)
        self.__dict__.update(
            disturbance=disturbance,
            navigation_feedback=navigation_feedback,
            sensor_noise_enabled=sensor_noise_enabled,
            execution_time=(float(fields['dynamics_time']) if fields.get('dynamics_time') is not None
                            and np.isfinite(fields['dynamics_time']) and fields['dynamics_time'] >= 0 else None),
            ned_pose=ned_pose,
            body_vel=body_vel,
            body_acc=body_acc,
            J_UV=J_UV,
            ned_vel=ned_vel,
            body_forces=body_forces,
            vehicle_control_power=vehicle_control_power,
            vehicle_control_energy=vehicle_control_energy,
            arm_control_power=arm_control_power,
            arm_control_energy=arm_control_energy,
            arm_payload_mass=arm_payload_mass,
            arm_gravity=arm_gravity,
        )
        if self.status == 'inactive':
            self.start_time = copy.copy(dynamics_sim_time)
            self.status = 'active'
        elif self.status == 'active':
            self.sim_time = dynamics_sim_time - self.start_time

    def get_state(self) -> Dict:
        xq = self.arm.get_state()
        xq['name'] = self.prefix
        xq['pose'] = self.ned_pose
        xq['body_vel'] = self.body_vel
        xq['body_acc'] = self.body_acc
        xq['ned_vel'] = self.ned_vel
        xq['body_forces'] = self.body_forces
        xq['vehicle_disturbance'] = (self.disturbance.copy()
                                     if getattr(self, 'disturbance', None) is not None else None)
        xq['vehicle_control_power_abs'] = self.vehicle_control_power
        xq['vehicle_control_energy_abs'] = self.vehicle_control_energy
        xq['arm_control_power_abs'] = self.arm_control_power
        xq['arm_control_energy_abs'] = self.arm_control_energy
        xq['arm_payload_mass'] = self.arm_payload_mass
        xq['arm_gravity'] = self.arm_gravity
        xq['status'] = self.status
        xq['sim_time'] = self.sim_time
        xq['execution_time'] = getattr(self,'execution_time',None)
        xq['prefix'] = self.prefix
        xq['mocap'] = self.mocap_latest
        return xq

    def get_energy_metrics(self) -> Dict:
        return {
            'prefix': self.prefix,
            'vehicle_control_power_abs': float(self.vehicle_control_power),
            'vehicle_control_energy_abs': float(self.vehicle_control_energy),
            'arm_control_power_abs': float(self.arm_control_power),
            'arm_control_energy_abs': float(self.arm_control_energy),
            'arm_payload_mass': float(self.arm_payload_mass),
            'arm_gravity': float(self.arm_gravity),
        }

    def _capture_issued_reference(self):
        """Capture the actual controller inputs once, before optional consumers."""
        capture_started_ns = time.perf_counter_ns()
        self._reference_capture_timing = None
        state = getattr(self, '_control_feedback_state', None)
        if state is None:
            getter = getattr(self, 'get_state', None)
            state = getter() if callable(getter) else {}
        state = dict(state)
        received = getattr(self, '_last_state_received', None)
        state['feedback_age_sec'] = (max(0., time.monotonic()-received)
                                     if received is not None else float('nan'))
        state['feedback_valid'] = not getattr(self, '_feedback_fault', False) and received is not None
        mode = getattr(self, 'control_mode', None)
        active = (state.get('status') == 'active' and not getattr(self, 'sim_reset_hold', True)
                  and mode in (ControlMode.PLANNER, ControlMode.REPLAY, ControlMode.REPLAY_SETTLE))
        gate = getattr(self, 'execution_gate', None)
        if gate is not None:
            active = active and bool(gate.authorized)
        arm = getattr(self, 'arm', None)
        reference = dict(
            pose=getattr(self, 'pose_command', [0.]*6),
            body_vel=getattr(self, 'body_vel_command', [0.]*6),
            body_acc=getattr(self, 'body_acc_command', [0.]*6),
            q=list(getattr(arm, 'q_command', [0.]*4))+[getattr(arm, 'grasp_command', 0.)],
            dq=list(getattr(arm, 'dq_command', [0.]*4))+[0.],
            ddq=list(getattr(arm, 'ddq_command', [0.]*4))+[0.])
        if mode == ControlMode.REPLAY:
            reference = getattr(self, '_replay_tracking_reference', None)
            active = active and reference is not None
            reference = dict(reference or {})
        if {'pose','body_vel'} <= reference.keys():
            pose = np.asarray(reference['pose'], float)
            body = np.asarray(reference['body_vel'], float)
            reference['trajectory_direction'] = R.from_euler('xyz', pose[3:]).apply(body[:3])
            world = getattr(self, '_reference_world_pose', None)
            if world is not None:
                reference['world_pose'] = world
        now_ns = self.node.get_clock().now().nanoseconds
        if not isinstance(now_ns, int):  # Unstamped unit-test/embedding clocks.
            now_ns = 0
        issued = IssuedReference.capture(state=state, reference=reference,
            reference_stamp_ns=getattr(self, '_reference_stamp_ns', None) or now_ns,
            feedback_stamp_ns=getattr(self, '_control_feedback_stamp_ns',
                                      getattr(self, '_state_stamp_ns', None)),
            plan_id=getattr(self, '_reference_plan_id', ''),
            plan_revision=getattr(self, 'motion_reference_revision', 0),
            execution_time_sec=getattr(self, '_control_tick', None), active=active)
        capture_completed_ns = time.perf_counter_ns()
        # Keep the captured object itself, rather than id(object), so a later
        # allocation cannot reuse an old identity and inherit its measurement.
        self._reference_capture_timing = (issued, dict(
            started_perf_counter_ns=capture_started_ns,
            completed_perf_counter_ns=capture_completed_ns,
            duration_sec=(capture_completed_ns-capture_started_ns)/1e9))
        return issued

    def _update_controller_performance_metrics(self, issued=None) -> Dict:
        issued = issued if issued is not None else Robot._capture_issued_reference(self)
        state, reference = dict(issued.state), dict(issued.reference)
        if issued.active and reference and callable(getattr(self, 'fk_eval', None)):
            actual_tool = tool_pose_from_sample(state, self.fk_eval,
                ARM_DEFAULTS.base_T0_new, ARM_DEFAULTS.tipOffset)
            if 'tool_pose' not in reference:
                reference['tool_pose'] = tool_pose_from_sample(reference, self.fk_eval,
                    ARM_DEFAULTS.base_T0_new, ARM_DEFAULTS.tipOffset)
            state['tool_geometry'] = {'mounting': np.asarray(ARM_DEFAULTS.base_T0_new).reshape(-1).tolist(),
                                      'tip': np.asarray(ARM_DEFAULTS.tipOffset).reshape(-1).tolist()}
            state['tool_pose'] = actual_tool
            if 'tool_velocity' not in reference and callable(getattr(self, 'tool_jacobian', None)):
                reference['tool_velocity'] = tool_velocity_from_sample(reference, self.tool_jacobian,
                    ARM_DEFAULTS.base_T0_new, ARM_DEFAULTS.tipOffset)
            issued = issued.with_derived(
                state={key: state[key] for key in ('tool_geometry', 'tool_pose')},
                reference={key: reference[key] for key in ('tool_pose', 'tool_velocity') if key in reference})
        self._issued_reference = issued
        self._metric_recording_inputs = (issued.state, issued.reference)
        metrics = self.performance_metrics.update(current=issued.state,
            reference=issued.reference, active=issued.active)
        self._last_computed_metrics = metrics
        return metrics

    def get_controller_performance_metrics(self) -> Dict:
        snapshot = self.performance_metrics.snapshot()
        received = getattr(self, '_last_state_received', None)
        age = max(0., time.monotonic() - received) if received is not None else float('nan')
        snapshot['feedback_age_sec'] = age
        snapshot['feedback_valid'] = bool(not getattr(self, '_feedback_fault', False)
                                         and np.isfinite(age) and age <= self.performance_metrics.max_sample_gap_sec)
        # RViz runs independently of command publication. Never show a cached
        # valid score indefinitely after commands or feedback have stopped.
        if self.sim_reset_hold or self.control_mode not in (
                ControlMode.PLANNER, ControlMode.REPLAY, ControlMode.REPLAY_SETTLE):
            snapshot.update(active=False, valid=False, status='inactive')
        elif (getattr(self, '_feedback_fault', False) or not np.isfinite(age)
              or age > self.performance_metrics.max_sample_gap_sec):
            snapshot.update(valid=False, status='feedback unavailable or stale',
                            effort_valid=False, energy_valid=False, tool_valid=False, settled=False)
        return snapshot

    def _publish_controller_performance_metrics(self, metrics=None) -> None:
        if metrics is None:
            metrics = self._update_controller_performance_metrics()
        msg = ControllerPerformance()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.header.frame_id = self.map_frame
        msg.robot_prefix = self.prefix
        # Map the versioned metric schema without substituting zero for absent
        # numeric data. Flags explicitly distinguish inactive/invalid samples.
        for name, field_type in msg.get_fields_and_field_types().items():
            if name in ('header', 'robot_prefix'):
                continue
            if field_type == 'double':
                setattr(msg, name, float(metrics.get(name, float('nan'))))
            elif field_type == 'double[4]':
                setattr(msg, name, np.asarray(metrics.get(name, [float('nan')] * 4), dtype=float).tolist())
            elif field_type == 'boolean':
                setattr(msg, name, bool(metrics.get(name, False)))
            elif field_type == 'uint32':
                setattr(msg, name, int(metrics.get(name, 2)))
            elif field_type == 'string':
                setattr(msg, name, str(metrics.get(name, 'unavailable')))
        self.performance_publisher.publish(msg)

    def try_transform_pose(
        self,
        pose_in_source: Pose,
        target_frame: str,
        source_frame: str,
        *,
        warn_context: str = "",
    ) -> Optional[Pose]:
        key = (target_frame, source_frame)
        try:
            tf = self.tf_buffer.lookup_transform(
                target_frame,
                source_frame,
                rclpy.time.Time(),
            )
        except TransformException as ex:
            now = time.monotonic()
            previous = self._tf_waiting.get(key)
            if previous is None:
                self.node.get_logger().info(
                    f"Waiting for TF: {target_frame} <- {source_frame} ({self.prefix})")
                self._tf_waiting[key] = now
            elif now - previous >= 5.0:
                msg = f"TF still unavailable: {target_frame} <- {source_frame}, {ex}"
                if warn_context:
                    msg = f"{warn_context}, {msg}"
                self.node.get_logger().warn(msg)
                self._tf_waiting[key] = now
            return None

        if self._tf_waiting.pop(key, None) is not None:
            self.node.get_logger().info(
                f"TF ready: {target_frame} <- {source_frame} ({self.prefix})")
        return do_transform_pose(pose_in_source, tf)

    def get_frame_pose_in_frame(self, source_frame: str, target_frame: str) -> Optional[Pose]:
        """
        Return the pose of source_frame expressed in target_frame, as geometry_msgs/Pose.
        Uses your existing try_transform_pose helper.
        """
        identity = Pose()
        identity.position.x = 0.0
        identity.position.y = 0.0
        identity.position.z = 0.0
        identity.orientation.w = 1.0
        identity.orientation.x = 0.0
        identity.orientation.y = 0.0
        identity.orientation.z = 0.0

        return self.try_transform_pose(
            pose_in_source=identity,
            target_frame=target_frame,
            source_frame=source_frame,
            warn_context=f"get_frame_pose_in_frame({self.prefix})",
        )

    def _pose_from_state_in_frame(self, dst_frame: str) -> Optional[Pose]:
        """
        Returns the robot base pose expressed in dst_frame, or None if TF is unavailable.
        Source pose is constructed from the robot NED state, expressed in self.map_frame.
        """
        # Build Pose in the source frame that TF actually knows about: self.map_frame
        # PoseX: NED (internal) -> NWU (ROS-ish), and we treat that as being in map_frame.
        pose_src = PoseX.from_pose(
            xyz=np.array(self.ned_pose[0:3], float),
            rot=np.array(self.ned_pose[3:6], float),
            rot_rep="euler_xyz",
            frame="NED",
        ).get_pose_as_Pose_msg(frame="NWU")

        # Use shared helper for TF lookup + transform + logging
        pose_dst = self.try_transform_pose(
            pose_in_source=pose_src,
            target_frame=dst_frame,
            source_frame=self.map_frame,
            warn_context=f"_pose_from_state_in_frame({self.prefix})",
        )
        return pose_dst

    def _pose_msg_from_xyz_quat_wxyz_nwu(
        self,
        xyz: Sequence[float],
        quat_wxyz: Sequence[float],
    ) -> Pose:
        """Build geometry_msgs/Pose from NWU xyz and quaternion (wxyz)."""
        p = Pose()
        p.position.x = float(xyz[0])
        p.position.y = float(xyz[1])
        p.position.z = float(xyz[2])
        p.orientation.w = float(quat_wxyz[0])
        p.orientation.x = float(quat_wxyz[1])
        p.orientation.y = float(quat_wxyz[2])
        p.orientation.z = float(quat_wxyz[3])
        return p

    def world_nwu_to_map_ned(
        self,
        xyz_world_nwu: Sequence[float],
        quat_world_wxyz: Sequence[float],
        *,
        warn_context: str = "",
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """
        Convert a pose given in 'world' frame (NWU) into (map-frame) NED pose.

        Returns:
        (p_cmd_ned, rpy_cmd_ned) where
            p_cmd_ned: (3,) np.ndarray
            rpy_cmd_ned: (3,) np.ndarray in euler_xyz
        Returns None if TF is not ready.
        """
        # 1) world pose (NWU) as geometry_msgs/Pose
        world_pose_nwu = self._pose_msg_from_xyz_quat_wxyz_nwu(
            xyz_world_nwu,
            quat_world_wxyz,
        )

        # 2) TF: world -> map_frame (still NWU representation, just different frame)
        map_pose_nwu = self.try_transform_pose(
            pose_in_source=world_pose_nwu,
            target_frame=self.map_frame,
            source_frame=self.world_frame,
            warn_context=warn_context or f"world_nwu_to_map_ned({self.prefix})",
        )
        if map_pose_nwu is None:
            return None

        # 3) Convert NWU pose message in map_frame to NED (p, rpy)
        p_cmd_ned, rpy_cmd_ned = PoseX.from_pose(
            xyz=np.array(
                [map_pose_nwu.position.x, map_pose_nwu.position.y, map_pose_nwu.position.z],
                dtype=float,
            ),
            rot=np.array(
                [
                    map_pose_nwu.orientation.w,
                    map_pose_nwu.orientation.x,
                    map_pose_nwu.orientation.y,
                    map_pose_nwu.orientation.z,
                ],
                dtype=float,
            ),
            rot_rep="quat_wxyz",
            frame="NWU",
        ).get_pose(frame="NED", rot_rep="euler_xyz")

        return np.asarray(p_cmd_ned, dtype=float), np.asarray(rpy_cmd_ned, dtype=float)

    def world_nwu_vect6_to_map_ned_vect6(
        self,
        vect6_world_nwu: Sequence[float],  # [vx, vy, vz, wx, wy, wz] in world NWU
        *,
        warn_context: str = "",
    ) -> Optional[np.ndarray]:
        """
        Convert a 6D twist given in 'world' frame (NWU) into a 6D twist in map frame (NED).

        Input ordering:  [vx, vy, vz, wx, wy, wz]
        Output ordering: [vx, vy, vz, wx, wy, wz] in NED components, expressed in map_frame.
        """

        # Lookup transform map <- world
        try:
            tf = self.tf_buffer.lookup_transform(
                self.map_frame,
                self.world_frame,
                rclpy.time.Time(),
            )
        except TransformException as ex:
            msg = f"TF not ready: {self.map_frame} <- world, {ex}"
            if warn_context:
                msg = f"{warn_context}, {msg}"
            self.node.get_logger().warn(msg)
            return None

        def _xform_vec3_world_to_map(vec3_world_nwu: Sequence[float]) -> np.ndarray:
            vmsg = Vector3Stamped()
            vmsg.header.frame_id = self.world_frame
            vmsg.header.stamp = self.node.get_clock().now().to_msg()
            vmsg.vector.x = float(vec3_world_nwu[0])
            vmsg.vector.y = float(vec3_world_nwu[1])
            vmsg.vector.z = float(vec3_world_nwu[2])

            v_map = do_transform_vector3(vmsg, tf)
            return np.asarray([v_map.vector.x, v_map.vector.y, v_map.vector.z], dtype=float)

        # 1) Rotate linear and angular parts into map_frame (still NWU axes)
        v_map_nwu = _xform_vec3_world_to_map(vect6_world_nwu[0:3])
        w_map_nwu = _xform_vec3_world_to_map(vect6_world_nwu[3:6])

        # 2) Convert NWU components -> NED components (same mapping for v and w)
        v_map_ned = np.asarray([v_map_nwu[0], -v_map_nwu[1], -v_map_nwu[2]], dtype=float)
        w_map_ned = np.asarray([w_map_nwu[0], -w_map_nwu[1], -w_map_nwu[2]], dtype=float)

        return np.concatenate([v_map_ned, w_map_ned])

    def to_ned_velocity(self, J_uv, body_vel):
        ned_velocity = J_uv@body_vel
        return ned_velocity
    
    def to_body_velocity(self, J_uv, eul, ned_vel):
        body_velocity = np.linalg.inv(J_uv)@ned_vel
        body_velocity = self.vehicle_ned2body_vel(eul, ned_vel)
        return body_velocity
    
    def to_body_acceleration(self, eul, ned_vel, ned_acc, v_c):
        body_acc = self.vehicle_ned2body_acc(eul, ned_vel, ned_acc, v_c)
        return body_acc

    def publish_robot_path_callback(self):
        if not self._path_recording_enabled:
            return

        # Publish the robot trajectory path to RViz
        now_msg = self.node.get_clock().now().to_msg()
        stamp_time = now_msg.sec + now_msg.nanosec * 1e-9
        if (
            self._last_path_pub_time is not None
            and (stamp_time - self._last_path_pub_time) < self.path_publish_period
        ):
            return
        self._last_path_pub_time = stamp_time

        tra_path_msg = Path()
        # Keep visualization paths stamp-less so RViz uses the latest TF instead of
        # intermittently dropping history when transforms lag during heavy loads.
        tra_path_msg.header.frame_id = self.map_frame

        # Create PoseStamped from ref_pos
        traj_pose = PoseStamped()
        traj_pose.header = tra_path_msg.header
        traj_pose.pose.position.x = float(self.ned_pose[0])
        traj_pose.pose.position.y = -float(self.ned_pose[1])
        traj_pose.pose.position.z = -float(self.ned_pose[2])
        traj_pose.pose.orientation.w = 1.0  # No rotation

        # Accumulate poses
        self.traj_path_poses.append(traj_pose)
        if self.max_traj_pose_count > 0 and len(self.traj_path_poses) > self.max_traj_pose_count:
            # Keep only the most recent poses to avoid timer overruns
            self.traj_path_poses = self.traj_path_poses[-self.max_traj_pose_count:]
        tra_path_msg.poses = self.traj_path_poses

        self.trajectory_path_publisher.publish(tra_path_msg)


    def normalize_angle(self, desired_yaw, current_yaw):
        # Compute the smallest angular difference
        angle_diff = desired_yaw - current_yaw
        angle_diff = (angle_diff + np.pi) % (2 * np.pi) - np.pi  # Normalize to (-π, π)

        # Adjust desired_yaw to ensure the shortest rotation path
        adjusted_desired_yaw = current_yaw + angle_diff
        return adjusted_desired_yaw

    def reset_vehicle_command_yaw_memory(self) -> None:
        self._last_vehicle_cmd_yaw = None
        self._last_vehicle_target_yaw = None
        self._last_vehicle_cmd_yaw_step = 0.0

    def continuous_vehicle_command_yaw(
        self,
        desired_yaw: float,
        fallback_yaw: float | None = None,
        max_step: float | None = None,
    ) -> float:
        command_reference_yaw = self._last_vehicle_cmd_yaw
        if command_reference_yaw is None:
            command_reference_yaw = float(self.ned_pose[5] if fallback_yaw is None else fallback_yaw)

        target_reference_yaw = self._last_vehicle_target_yaw
        if target_reference_yaw is None:
            target_reference_yaw = float(command_reference_yaw)
        target_yaw = self.normalize_angle(float(desired_yaw), float(target_reference_yaw))
        self._last_vehicle_target_yaw = float(target_yaw)

        delta = float(target_yaw) - float(command_reference_yaw)
        if max_step is not None and max_step > 0.0:
            delta = np.clip(delta, -float(max_step), float(max_step))
        command_yaw = float(command_reference_yaw) + float(delta)
        self._last_vehicle_cmd_yaw = command_yaw
        self._last_vehicle_cmd_yaw_step = float(delta)
        return command_yaw

    def continuous_vehicle_reference_pose(
        self,
        target_pose: Sequence[float],
        fallback_yaw: float | None = None,
        max_step: float | None = None,
    ) -> np.ndarray:
        target = np.asarray(target_pose, dtype=float).copy()
        if target.shape[0] < 6:
            raise ValueError("vehicle target pose must contain 6 values")
        target[5] = self.continuous_vehicle_command_yaw(
            float(target[5]),
            fallback_yaw=fallback_yaw,
            max_step=max_step,
        )
        return target

    def authorize_motion(self, *, reset_controller=True, components=('vehicle', 'manipulator')) -> bool:
        """Called only for an accepted execution action, never marker edits."""
        gate = getattr(self, 'execution_gate', None)
        if gate is None:
            return True
        if not gate.ready():
            return gate.authorize(components)
        if reset_controller and not gate.authorized:
            controller = self.active_controller_instance()
            if controller is not None and hasattr(controller, 'reset_controller_state'):
                controller.reset_controller_state()
        return gate.authorize(components)

    def start_arm_hold(self, controller_name='PID', target=None):
        """Explicit arm-only action; preserve controller memory on normal handoff."""
        gate = self.execution_gate
        if gate is None or not gate.ready():
            raise ValueError('Arm hold requires fresh feedback and active controllers')
        state = self.get_state()
        measured = np.asarray(list(state['q']) + list(state['grasper_q']), dtype=float)
        reference = measured.copy() if target is None else np.asarray(target, dtype=float).copy()
        if measured.shape != (5,) or reference.shape != (5,) or not np.isfinite(np.r_[measured, reference]).all():
            raise ValueError('Arm hold requires five finite joint positions')
        if np.any(reference[:4] < self.ik_joint_lower) or np.any(reference[:4] > self.ik_joint_upper):
            raise ValueError('Arm hold target outside actuator limits')
        controller = self.controller_instance(controller_name)
        if controller is None or self._controller_is_replay(controller):
            raise ValueError('Arm hold requires a feedback controller')
        previous = self.active_controller_instance()
        continuing_feedback = (previous is controller or
            (self._controller_is_replay(previous) and
             getattr(self, '_arm_hold_controller', None) is controller))
        self.abrupt_planner_stop(publish_zero=False)
        self.cancel_replay_settle(mark_failed=False)
        self._zero_teleop_commands()
        self._clear_menu_grasper_effort()
        self._arm_hold_target = reference
        self._arm_hold_controller = controller
        self._hold_after_arm_replay = False
        # set_control_mode intentionally zeros on arbitrary mode changes. This
        # validated handoff instead retains the current feedback controller.
        self.control_mode = ControlMode.ARM_HOLD
        self.controller_name = controller_name
        self.arm_controller_fn = controller.arm_controller
        self.vehicle_controller_fn = controller.vehicle_controller
        if not continuing_feedback:
            controller.reset_controller_state()
        if not self.authorize_motion(reset_controller=False, components=('manipulator',)):
            self.stop_execution()
            raise ValueError('Arm hold authorization failed')

    def publish_arm_hold(self, state):
        if not self.execution_gate.allows_output('manipulator'):
            self.publish_commands([0.] * 6, [0.] * 5)
            return
        effort = np.asarray(self._arm_hold_controller.arm_controller(
            q=list(state['q']) + list(state['grasper_q']),
            q_dot=list(state['dq']) + list(state['grasper_qdot']),
            q_ref=self._arm_hold_target.tolist(), dq_ref=[0.] * 5,
            ddq_ref=[0.] * 5, dt=state['dt'],
            feedback=state,
        ), dtype=float).reshape(-1)
        if effort.shape != (5,) or not np.isfinite(effort).all():
            raise ValueError('Arm hold controller returned invalid effort')
        self.publish_commands([0.] * 6, effort.tolist())

    def start_arm_replay_from_hold(self, replay):
        """One reference pass using the held controller/model, without a reset."""
        if replay is None:
            raise ValueError('CmdReplay is unavailable')
        if self.control_mode != ControlMode.ARM_HOLD or not self.execution_gate.ready():
            raise ValueError('Reference playback requires an active arm hold')
        if not self.execution_gate.allows_output('manipulator'):
            raise ValueError('Arm hold is not authorized')
        if (replay.manipulator_subsystem_mode() != 'track_reference'
                or replay.vehicle_subsystem_mode() != 'zero_command'
                or replay.repeats != 1 or not replay.has_valid_playback()):
            raise ValueError('Hold handoff requires one arm-reference pass and zero vehicle command')
        feedback = self.controller_instance(replay.feedback_controller_name())
        if feedback is not self._arm_hold_controller:
            raise ValueError('Reference playback must use the held feedback controller')
        first, velocity, acceleration = replay.arm_reference_at(0)
        last, last_velocity, last_acceleration = replay.arm_reference_at(len(replay.times_sec)-1)
        positions = np.asarray(replay.arm_reference_position)
        velocities = np.asarray(replay.arm_reference_velocity)
        accelerations = np.asarray(replay.arm_reference_acceleration)
        intervals = np.diff(np.asarray(replay.times_sec, dtype=float))
        if not np.isfinite(intervals).all() or np.any(intervals <= 0):
            raise ValueError('Reference times must increase strictly')
        if (positions.ndim != 2 or positions.shape[1] != 5 or not np.isfinite(positions).all()
                or velocities.shape != positions.shape or accelerations.shape != positions.shape
                or not np.isfinite(velocities).all() or not np.isfinite(accelerations).all()
                or np.any(np.abs(velocities[:, :4]) > self.ik_joint_velocity)
                or np.any(np.abs(np.diff(positions[:, :4], axis=0))
                          > intervals[:, None] * self.ik_joint_velocity + 1e-9)
                or not np.allclose(positions[:, 4], self._arm_hold_target[4], atol=1e-9, rtol=0)
                or np.any(np.abs(velocities[:, 4]) > 1e-9)
                or np.any(np.abs(accelerations[:, 4]) > 1e-9)
                or np.any(positions[:, :4] < self.ik_joint_lower)
                or np.any(positions[:, :4] > self.ik_joint_upper)
                or not np.allclose(first, self._arm_hold_target, atol=1e-6, rtol=0)
                or not np.isfinite(np.r_[velocity, acceleration, last_velocity, last_acceleration]).all()
                or np.any(np.abs(np.r_[velocity, acceleration, last_velocity, last_acceleration]) > 1e-6)):
            raise ValueError('Reference must join the hold continuously and finish at rest inside limits')
        if not replay.begin_sequence(False):
            raise ValueError('Reference playback could not begin')
        replay.mark_reset_succeeded()
        self._hold_after_arm_replay = True
        self._arm_replay_final_target = np.asarray(last).copy()
        self.controller_name = 'CmdReplay'
        self.arm_controller_fn = replay.arm_controller
        self.vehicle_controller_fn = replay.vehicle_controller
        self.control_mode = ControlMode.REPLAY

    def stop_execution(self):
        self.motion_request_revision = getattr(self, 'motion_request_revision', 0) + 1
        self._hold_after_arm_replay = False
        self.cancel_replay_settle(mark_failed=True)
        self.abrupt_planner_stop()
        self._zero_teleop_commands()
        self.teleop_wrench_body_6 = [0.0] * 6
        self.teleop_arm_effort_5 = [0.0] * 5
        self._clear_menu_grasper_effort()
        controller = self.active_controller_instance()
        if controller is not None and hasattr(controller, 'mark_reset_failed'):
            controller.mark_reset_failed()
        self.publish_vehicle_and_arm([0.0] * 6, [0.0] * 5)

    def publish_vehicle_and_arm(
        self,
        wrench_body_6: Sequence[float],
        arm_effort_5: Sequence[float],
    ) -> None:
        gate = getattr(self, 'execution_gate', None)
        if gate is not None:
            if not gate.allows_output('vehicle'):
                wrench_body_6 = [0.0] * 6
            if not gate.allows_output('manipulator'):
                arm_effort_5 = [0.0] * 5
        # Read the same ROS header stamp at the same publication boundary as
        # before. Durations below use only monotonic differences; they never
        # subtract this ROS stamp from a perf_counter value.
        command_stamp = self.node.get_clock().now().to_msg()
        stamp_anchor_ns = time.perf_counter_ns()
        veh_msg = vehicle_wrench_message(self.prefix, wrench_body_6, command_stamp)
        arm_msg = arm_effort_message(arm_effort_5)
        issued = getattr(self, '_pending_issued_reference', None)
        self._pending_issued_reference = None
        capture_location = 'precomputed' if issued is not None else 'after_command_stamp'
        post_stamp_capture_sec = 0.0
        if issued is None:
            capture_call_started_ns = time.perf_counter_ns()
            issued = Robot._capture_issued_reference(self)
            post_stamp_capture_sec = (time.perf_counter_ns()-capture_call_started_ns)/1e9
        captured_timing = getattr(self, '_reference_capture_timing', None)
        capture_timing = (dict(captured_timing[1]) if captured_timing is not None
                          and captured_timing[0] is issued else None)
        vehicle_publish_started_ns = time.perf_counter_ns()
        self.vehicle_effort_command_publisher.publish(veh_msg)
        vehicle_publish_completed_ns = time.perf_counter_ns()
        arm_publish_started_ns = time.perf_counter_ns()
        self.manipulator_effort_command_publisher.publish(arm_msg)
        both_publish_completed_ns = time.perf_counter_ns()
        self._metric_recorded_command = {
            'vehicle_wrench_body': list(wrench_body_6), 'arm_effort': list(arm_effort_5),
            'semantics': 'published command after execution gate; not measured applied effort'}
        issued = issued.committed(
            int(veh_msg.header.stamp.sec)*1_000_000_000+int(veh_msg.header.stamp.nanosec))
        publication_timing = dict(schema_version=1,
            command_stamp_ns=issued.command_stamp_ns,
            reference_stamp_ns=issued.reference_stamp_ns,
            feedback_stamp_ns=issued.feedback_stamp_ns,
            control_cycle_sequence=(getattr(self, '_control_cycle_sequence', None)
                if getattr(self, '_control_cycle_timing_in_progress', False) else None),
            clock='perf_counter_ns monotonic durations; ROS stamps identify the command only',
            definition=('stamp_anchor is sampled immediately after the existing ROS command-header '
                'stamp read. The total ends when both publisher calls return; it includes message '
                'construction, any post-stamp reference capture, publisher calls and scheduling '
                'within those intervals. Publisher-return timing is not DDS delivery or actuator '
                'application latency. Reference capture may precede the stamp and must not be '
                'added to the total a second time.'),
            stamp_anchor_perf_counter_ns=stamp_anchor_ns,
            both_publish_return_perf_counter_ns=both_publish_completed_ns,
            stamp_to_both_publish_return_sec=(both_publish_completed_ns-stamp_anchor_ns)/1e9,
            prepublication_after_stamp_sec=(vehicle_publish_started_ns-stamp_anchor_ns)/1e9,
            vehicle_publish_call_sec=(vehicle_publish_completed_ns-vehicle_publish_started_ns)/1e9,
            inter_publish_gap_sec=(arm_publish_started_ns-vehicle_publish_completed_ns)/1e9,
            arm_publish_call_sec=(both_publish_completed_ns-arm_publish_started_ns)/1e9,
            post_stamp_reference_capture_sec=post_stamp_capture_sec,
            reference_capture_location=capture_location,
            reference_capture=capture_timing)
        self._command_publication_timing = dict(publication_timing)
        self._issued_reference = issued
        self._metric_recording_inputs = (issued.state, issued.reference)
        observers = getattr(self, 'reference_observers', None)
        if observers is None:
            self.reference_observers = observers = ObserverRegistry()
        logger = self.node.get_logger()
        metrics_owner = getattr(self, 'performance_metrics', None)
        if metrics_owner is not None:
            observers.run('metrics calculation', Robot._update_controller_performance_metrics, self, issued,
                on_failure=lambda error: metrics_owner.invalidate(f'metrics calculation failed: {error}',
                                                                 active=issued.active), logger=logger)
            metrics = metrics_owner.snapshot()
            observers.run('metrics publication', self._publish_controller_performance_metrics,
                          metrics, logger=logger)
        pending_lyapunov = getattr(self, '_pending_lyapunov', None)
        self._pending_lyapunov = None
        if pending_lyapunov is not None:
            observers.run('Lyapunov diagnostics', self.lyapunov_recorder.publish,
                **pending_lyapunov, command_stamp_ns=issued.command_stamp_ns,
                published_command=list(wrench_body_6)+list(arm_effort_5), logger=logger)
        committed = self._issued_reference
        reference_pub = getattr(self, 'reference_pub', None)
        if (reference_pub is not None and committed.active
                and 'world_pose' in committed.reference):
            observers.run('reference publication', reference_pub.publish_issued, committed, logger=logger)
        trace = getattr(self, 'controller_trace', None)
        if trace is not None and metrics_owner is not None:
            observers.run('controller trace', trace.kinematics, self,
                stamp_message(committed.command_stamp_ns), committed.state, committed.reference,
                metrics_owner.snapshot(), issued=committed,
                publication_timing=publication_timing, logger=logger)
        observers.run('reference markers', Robot._publish_reference_markers, self, committed, logger=logger)
    
    def _now_sec(self) -> float:
        return self.node.get_clock().now().nanoseconds * 1e-9

    def _execution_now(self) -> float:
        """The control-loop owner reads the execution clock once per tick."""
        if getattr(self, '_in_control_cycle', False):
            return self._control_tick
        clock = getattr(self, 'execution_clock', None)
        if clock is None:
            self.execution_clock = clock = ExecutionClock(
                use_ros_time=getattr(self, '_control_uses_ros_time', False))
        return clock.now(self.node.get_clock().now().nanoseconds)

    def _clear_menu_grasper_effort(self) -> None:
        if hasattr(self, "controller_lock"):
            with self.controller_lock:
                self._menu_grasper_effort = 0.0
                self._menu_grasper_until_sec = 0.0
        else:
            self._menu_grasper_effort = 0.0
            self._menu_grasper_until_sec = 0.0

    def command_grasper_from_menu(self, action: str) -> bool:
        motion = getattr(self, '_whole_body_motion', None)
        if motion is not None:
            if not motion['finished']:
                self.node.get_logger().warning('Finish or stop whole-body motion before moving the grasper')
                return False
            Robot._clear_whole_body_motion(self)
        if self.control_mode != ControlMode.PLANNER or self._active_controller_is_replay():
            self._clear_menu_grasper_effort()
            self.node.get_logger().warn(
                f"Grasper menu {action} rejected for {self.prefix}; "
                "select a feedback controller such as PID or InvDyn first."
            )
            return False

        gate = getattr(self, 'execution_gate', None)
        if gate is not None and not gate.allows_output('manipulator'):
            if action not in ('open', 'close') or not gate.ready():
                return False
            if not gate.authorized:
                self.hold_current_state_with_feedback()
            if not self.authorize_motion(components=('manipulator',)):
                return False
        if action == "open":
            self.arm.open_grasper()
            effort = self.grasper_menu_open_effort
        elif action == "close":
            self.arm.close_grasper()
            effort = self.grasper_menu_close_effort
        else:
            return False

        self.enable_planner_output()
        until_sec = self._now_sec() + max(0.0, self.grasper_menu_effort_duration)
        if hasattr(self, "controller_lock"):
            with self.controller_lock:
                self._menu_grasper_effort = effort
                self._menu_grasper_until_sec = until_sec
        else:
            self._menu_grasper_effort = effort
            self._menu_grasper_until_sec = until_sec
        self.node.get_logger().info(
            f"Grasper menu {action} requested for {self.prefix}; "
            f"applying axis_a effort {effort:.3f} for {self.grasper_menu_effort_duration:.2f}s."
        )
        return True

    def _apply_menu_grasper_effort(self, arm_effort_5: Sequence[float]) -> list:
        arm_effort = list(arm_effort_5)
        if len(arm_effort) < 5:
            arm_effort.extend([0.0] * (5 - len(arm_effort)))
        if self.control_mode != ControlMode.PLANNER or self._active_controller_is_replay():
            self._clear_menu_grasper_effort()
            return arm_effort

        now_sec = self._now_sec()
        if hasattr(self, "controller_lock"):
            with self.controller_lock:
                effort = self._menu_grasper_effort
                active = now_sec < self._menu_grasper_until_sec
                if not active:
                    self._menu_grasper_effort = 0.0
                    self._menu_grasper_until_sec = 0.0
        else:
            effort = self._menu_grasper_effort
            active = now_sec < self._menu_grasper_until_sec
            if not active:
                self._menu_grasper_effort = 0.0
                self._menu_grasper_until_sec = 0.0

        if active:
            arm_effort[4] = effort
        return arm_effort

    # ForwardCommandController
    def _paired_control(self, vehicle_fn, arm_fn, **kwargs):
        """Keep one evaluation attached to its resulting command publication."""
        started_ns = time.perf_counter_ns()
        try:
            self._pending_lyapunov = None
            owner = getattr(vehicle_fn, '__self__', None)
            try:
                return paired_control(vehicle_fn, arm_fn, **kwargs)
            finally:
                joint_owner = (owner is getattr(arm_fn, '__self__', None)
                               and callable(getattr(owner, 'whole_body_controller', None)))
                evaluation = getattr(owner, 'last_evaluation', None) if joint_owner else None
                recorder = getattr(self, 'lyapunov_recorder', None)
                if evaluation is not None and recorder is not None:
                    feedback = kwargs.get('feedback') or {}
                    record = dict(owner=owner, evaluation=evaluation,
                        control_stamp_ns=feedback.get('control_time_ns', 0),
                        feedback_stamp_ns=getattr(self, '_control_feedback_stamp_ns', None),
                        interval_sec=kwargs['dt'])
                    if evaluation['valid']:
                        self._pending_lyapunov = record
                    else:
                        # Publish a failed solve before the fault handler issues a stop.
                        # An observer failure must never replace the controller error.
                        try:
                            recorder.publish(**record, command_stamp_ns=0)
                        except Exception as error:
                            self.node.get_logger().error(f'Lyapunov failure telemetry: {error}')
        finally:
            self._control_cycle_model_selection_duration_ns = (
                getattr(self, '_control_cycle_model_selection_duration_ns', 0)
                + time.perf_counter_ns() - started_ns)
            self._control_cycle_model_selection_calls = (
                getattr(self, '_control_cycle_model_selection_calls', 0) + 1)

    def publish_commands(self, wrench_body_6: Sequence[float], arm_effort_5: Sequence[float]):
        wrench = np.asarray(wrench_body_6, dtype=float)
        effort = np.asarray(self._apply_menu_grasper_effort(arm_effort_5), dtype=float)
        if wrench.shape != (6,) or effort.shape != (5,) or not np.isfinite(np.r_[wrench, effort]).all():
            raise ValueError('Controller commands must be finite vehicle[6] and arm[5] vectors')
        self.publish_vehicle_and_arm(wrench.tolist(), effort.tolist())

    def publish_vehicle_pwms(self,
                             pwm_thruster_8: Sequence[float]):
        vehicle_pwm = vehicle_pwm_message(pwm_thruster_8)
        self.vehicle_pwm_command_publisher.publish(vehicle_pwm)

    def listener_callback(self, msg: DynamicJointState):
        epochs = {}
        for name, values in zip(msg.joint_names, msg.interface_values):
            component = ('vehicle' if name == getattr(self, 'floating_base_IOs', self.prefix+'IOs') else
                         'manipulator' if name == getattr(self, 'arm_IOs', self.prefix+'_arm_IOs') else None)
            if component is not None:
                fields = dict(zip(values.interface_names, values.values))
                epoch = (fields.get('sim_generation'), fields.get('estimator_step'))
                epochs[component] = (tuple(epoch) if all(v is not None and np.isfinite(v)
                    and v >= 0 and v == int(v) for v in epoch) else None)
        try:
            self.update_state(msg)
        except (ValueError, IndexError) as error:
            if not getattr(self, '_feedback_fault', False):
                self.node.get_logger().error(f"[{self.prefix}] Invalid feedback: {error}")
            self._feedback_fault = True
            self._planning_velocity_window = None
            return
        self._feedback_fault = False
        self._state_epochs = epochs
        self._last_state_received = time.monotonic()
        self._state_stamp_ns = msg.header.stamp.sec*1_000_000_000+msg.header.stamp.nanosec
        vehicle_epoch = epochs.get('vehicle')
        if vehicle_epoch is not None and getattr(self, '_whole_body_configuration', None) is not None:
            if getattr(self, '_planning_velocity_window', None) is None:
                from simlab.whole_body_execution import PlanningVelocityWindow
                self._planning_velocity_window = PlanningVelocityWindow()
            self._planning_velocity_window.add(
                self._state_stamp_ns, vehicle_epoch[0], self.body_vel, self.ned_pose)
        else:
            self._planning_velocity_window = None
        pending = getattr(self, '_state_feedback_pending', None)
        if pending is not None and pending['after_stamp_ns'] is not None:
            stamp_ns = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
            advanced = all(epochs.get(part) is not None
                and (before is None or (epochs[part][0] == before[0] and epochs[part][1] > before[1]))
                for part, before in pending.get('after_epochs', {}).items())
            if stamp_ns > pending['after_stamp_ns'] and advanced:
                # Reset/resume acknowledges physics, not state delivery. Use a
                # subsequent coherent state frame for positions and estimates alike.
                self._state_feedback_pending = None
                pending['success']()

    def world_robot_task_pose_callback(self):
        pose_world = self.get_frame_pose_in_frame(self.joint4_frame, self.world_frame)
        if pose_world is None:
            return
        self.task_pose_in_world = pose_world

    def _pose_to_xyz_quat_wxyz(self, pose: Pose):
        xyz = np.array([pose.position.x, pose.position.y, pose.position.z], dtype=float)
        quat_wxyz = np.array(
            [pose.orientation.w, pose.orientation.x, pose.orientation.y, pose.orientation.z],
            dtype=float
        )
        return xyz, quat_wxyz

    def _get_vehicle_goal_from_marker(self, goal_pose:Pose):
        goal_xyz = np.array([goal_pose.position.x, goal_pose.position.y, goal_pose.position.z], dtype=float)
        goal_quat_wxyz = np.array(
            [goal_pose.orientation.w, goal_pose.orientation.x, goal_pose.orientation.y, goal_pose.orientation.z],
            dtype=float
        )
        return goal_xyz, goal_quat_wxyz

    def _log_plan_context(self, start_xyz, start_quat_wxyz, goal_xyz, goal_quat_wxyz) -> None:
        self.node.get_logger().info(
            f"Planning for {self.prefix}, "
            f"start_xyz={np.array(start_xyz, float).round(3).tolist()}, "
            f"goal_xyz={np.array(goal_xyz, float).round(3).tolist()}"
        )

    def _save_vehicle_goal_from_target(self, goal_xyz, goal_quat_wxyz):
        goal_xyz_world_nwu, goal_quat_wxyz_world = goal_xyz, goal_quat_wxyz

        # Convert world (NWU) -> map (NED)
        res = self.world_nwu_to_map_ned(
            xyz_world_nwu=goal_xyz_world_nwu,
            quat_world_wxyz=goal_quat_wxyz_world,
            warn_context=f"save goal world->map ({self.prefix})",
        )
        if res is None:
            self.final_goal_map_ned_6 = None
            return

        p_goal_ned, rpy_goal_ned = res
        self.final_goal_map_ned_6 = np.array(
            [p_goal_ned[0], p_goal_ned[1], p_goal_ned[2],
            rpy_goal_ned[0], rpy_goal_ned[1], rpy_goal_ned[2]],
            dtype=float,
        )

    def _on_planner_action_result(self, plan_result: Dict[str, Any]) -> None:
        if getattr(self, "scene_switch_hold", False) or self.sim_reset_hold or self._replay_is_active() or not self._accept_planner_results:
            if self.planner is not None:
                self.planner.planned_result = None
            if self.vehicle_cart_traj is not None:
                self.vehicle_cart_traj.active = False
            self.node.get_logger().info(
                f"Ignoring stale planner result for {self.prefix} after reset/stop."
            )
            return

        if plan_result.get("is_success", False):
            gate = getattr(self, 'execution_gate', None)
            if gate is not None:
                pose_now = self._pose_from_state_in_frame(self.world_frame)
                moved = (pose_now is None or np.linalg.norm(np.asarray(
                    [pose_now.position.x, pose_now.position.y, pose_now.position.z])
                    - np.asarray(self.start_xyz)) > 0.05)
                if not gate.ready():
                    self.abrupt_planner_stop()
                    self.node.get_logger().warning('Plan rejected: feedback/controllers unavailable')
                    return
                if moved and not self._preserve_active_plan_on_failure:
                    # Reject the stale path, not the already-authorized feedback
                    # hold. Zeroing effort here creates drift and endless rejects.
                    keep_hold = gate.authorized
                    distance = np.linalg.norm(np.asarray(
                        [pose_now.position.x, pose_now.position.y, pose_now.position.z])
                        - np.asarray(self.start_xyz)) if pose_now is not None else float('nan')
                    if keep_hold:
                        # The planning request already installed a hold target.
                        # Keep that target and its controller integrators intact.
                        self._accept_planner_results = False
                        self.final_goal_map_ned_6 = None
                        if self.planner is not None:
                            self.planner.planned_result = None
                    else:
                        self.abrupt_planner_stop()
                    self.node.get_logger().warning(
                        f'Plan rejected: start moved {distance:.3f} m; '
                        + ('feedback hold retained; replan when settled' if keep_hold else 'replan from current state'))
                    return
            preserve_yaw_memory = bool(self._preserve_active_plan_on_failure)
            stored_plan_result = dict(plan_result)
            trajectory_start_xyz = np.asarray(self.start_xyz, dtype=float).reshape(3)
            trajectory_start_quat = np.asarray(self.start_quat_wxyz, dtype=float).reshape(4)
            if preserve_yaw_memory:
                pose_now = self._pose_from_state_in_frame(self.world_frame)
                if pose_now is not None:
                    trajectory_start_xyz, start_quat_wxyz_raw = self._pose_to_xyz_quat_wxyz(pose_now)
                    trajectory_start_quat = yaw_only_quat_wxyz(start_quat_wxyz_raw)
                    stored_plan_result = self._trim_plan_result_to_current_pose(
                        stored_plan_result,
                        trajectory_start_xyz,
                        trajectory_start_quat,
                    )
            self._preserve_active_plan_on_failure = False
            self.node.get_logger().info(
                f"Planner action produced {int(stored_plan_result.get('count', 0))} waypoints for {self.prefix}"
            )
    
            path_xyz = np.asarray(stored_plan_result["xyz"], dtype=float)
            self._start_vehicle_trajectory(
                trajectory_start_xyz,
                trajectory_start_quat,
                path_xyz,
                preserve_yaw_memory=preserve_yaw_memory,
                plan_result=stored_plan_result,
            )

        else:
            if not self._preserve_active_plan_on_failure and self.planner is not None:
                self.planner.planned_result = dict(plan_result)
            self.node.get_logger().warn(
                f"Planner action failed for {self.prefix}, "
                f"message='{plan_result.get('message', '')}'"
            )
            if self._preserve_active_plan_on_failure:
                self.node.get_logger().warn(
                    f"Keeping active trajectory for {self.prefix} after failed non-destructive replan."
                )
            self._preserve_active_plan_on_failure = False

    @staticmethod
    def _trim_plan_result_to_current_pose(
        plan_result: Dict[str, Any],
        current_xyz: Sequence[float],
        current_quat_wxyz: Sequence[float],
    ) -> Dict[str, Any]:
        result = dict(plan_result)
        try:
            path_xyz = np.asarray(result.get("xyz", []), dtype=float).reshape(-1, 3)
            path_quat = np.asarray(result.get("quat_wxyz", []), dtype=float).reshape(-1, 4)
            current_xyz = np.asarray(current_xyz, dtype=float).reshape(3)
            current_quat = np.asarray(current_quat_wxyz, dtype=float).reshape(4)
        except Exception:
            return result

        if path_xyz.shape[0] == 0 or path_quat.shape[0] != path_xyz.shape[0]:
            return result
        if path_xyz.shape[0] == 1:
            trimmed_xyz = np.vstack([current_xyz, path_xyz[-1]])
            trimmed_quat = np.vstack([current_quat, path_quat[-1]])
            result["xyz"] = trimmed_xyz
            result["quat_wxyz"] = trimmed_quat
            result["count"] = int(trimmed_xyz.shape[0])
            return result

        best_idx = 0
        best_alpha = 0.0
        best_dist = float("inf")
        for idx in range(path_xyz.shape[0] - 1):
            start = path_xyz[idx]
            end = path_xyz[idx + 1]
            segment = end - start
            denom = float(np.dot(segment, segment))
            if denom <= 1e-12:
                alpha = 0.0
                closest = start
            else:
                alpha = float(np.clip(np.dot(current_xyz - start, segment) / denom, 0.0, 1.0))
                closest = start + alpha * segment
            dist = float(np.linalg.norm(current_xyz - closest))
            if dist < best_dist:
                best_idx = idx
                best_alpha = alpha
                best_dist = dist

        first_keep = best_idx + 1
        if best_alpha > 0.90 and first_keep + 1 < path_xyz.shape[0]:
            first_keep += 1
        while first_keep < path_xyz.shape[0] - 1 and float(np.linalg.norm(path_xyz[first_keep] - current_xyz)) < 0.15:
            first_keep += 1

        suffix_xyz = path_xyz[first_keep:]
        suffix_quat = path_quat[first_keep:]
        if suffix_xyz.shape[0] == 0:
            suffix_xyz = path_xyz[-1:]
            suffix_quat = path_quat[-1:]

        trimmed_xyz = np.vstack([current_xyz, suffix_xyz])
        trimmed_quat = np.vstack([current_quat, suffix_quat])
        result["xyz"] = trimmed_xyz
        result["quat_wxyz"] = trimmed_quat
        result["count"] = int(trimmed_xyz.shape[0])
        return result

    def _cancel_motion_calculation(self):
        self._pending_whole_body_reference = None
        self._motion_calculation = None
        client = getattr(self, 'planning_client', None)
        if client is not None:
            client.cancel()

    def _submit_planning_request(self, kind, payload, apply, *, timeout=30., diagnostic_id=None):
        """Submit captured inputs to the launch-owned planner; apply only current results."""
        self._cancel_motion_calculation()
        client = self.planning_client
        if not client.ready(kind):
            self.node.get_logger().warning('Planning server unavailable; previous reference retained')
            return False
        epoch = getattr(self, '_navigation_epoch', 0)
        mode, task_space = self.control_mode, self.task_based_controller
        axis = np.array(self.ik_tool_axis, copy=True)
        revision = self.planning_scene_revision()
        token = object()
        self._motion_calculation = token
        context = f' [task_solver request_id={diagnostic_id}]' if diagnostic_id else ''

        def current():
            return (getattr(self, '_motion_calculation', None) is token
                    and epoch == getattr(self, '_navigation_epoch', 0)
                    and mode == self.control_mode and task_space == self.task_based_controller
                    and np.array_equal(axis, self.ik_tool_axis)
                    and revision == self.planning_scene_revision()
                    and not self.sim_reset_hold and not getattr(self, 'scene_switch_hold', False)
                    and not self._replay_is_active())

        def accepted(result):
            valid = current()
            if getattr(self, '_motion_calculation', None) is token:
                self._motion_calculation = None
            if valid:
                apply(result)

        def failed(message):
            if getattr(self, '_motion_calculation', None) is not token:
                return
            self._motion_calculation = None
            self.node.get_logger().debug(message)
            self.node.get_logger().warning(
                f'Motion calculation rejected{context}; current reference retained: {failure_summary(message)}')

        kwargs = dict(robot_prefix=self.prefix, scene_revision=revision, time_limit=timeout,
                      on_success=accepted, on_failure=failed)
        if kind == 'endpoint':
            sent = client.submit_endpoint(payload['solver_name'], payload['request'], **kwargs)
        elif kind == 'vehicle':
            sent = client.submit_vehicle(payload, **kwargs)
        elif kind == 'whole_body':
            sent = client.submit_whole_body(payload, **kwargs)
        else:
            self._motion_calculation = None
            raise ValueError('Unknown planning request type')
        if not sent and getattr(self, '_motion_calculation', None) is token:
            self._motion_calculation = None
        return sent

    def _start_vehicle_trajectory(
        self,
        start_xyz,
        start_quat_wxyz,
        path_xyz: np.ndarray,
        *,
        preserve_yaw_memory: bool = False,
        plan_result=None,
    ) -> None:
        if not preserve_yaw_memory:
            self.reset_vehicle_command_yaw_memory()
        try:
            current_velocity_world = self._current_vehicle_velocity_world_nwu()
        except ValueError as error:
            self.node.get_logger().warning(f'Trajectory rejected; measured velocity unavailable: {error}')
            return
        previous_generator = self.vehicle_cart_traj
        if not hasattr(previous_generator,'install_pose_calculation'):
            raise ValueError('Vehicle generator must support the common timed-pose reference contract')
        generator = type(previous_generator)(self.node,3,previous_generator.control_dt,
                                              previous_generator.max_waypoints)
        generator.start_from_path(current_position=list(start_xyz),path_xyz=path_xyz,
            max_vel=self.max_traj_vel,max_acc=self.max_traj_acc,max_jerk=self.max_traj_jerk,
            current_velocity=current_velocity_world)
        settings = generator.calculation_request()
        generator.active = False
        from simlab.motion_planning.whole_body import whole_body_defaults
        defaults = whole_body_defaults(self._ik_resource_directory)
        angular = {name:defaults[name+'_limits'][3:6] for name in ('velocity','acceleration','jerk')}
        mode = self.vehicle_path_yaw_mode
        positions = np.asarray(path_xyz,float)
        if not np.allclose(positions[0],start_xyz,atol=1e-10,rtol=0):
            positions = np.vstack((start_xyz,positions))
        goal_quat = (np.asarray(plan_result['quat_wxyz'][-1],float)
                     if plan_result is not None else np.asarray(start_quat_wxyz,float))
        configurations = np.column_stack((positions,np.tile(goal_quat,(len(positions),1))))
        configurations[0,3:7] = start_quat_wxyz

        def reject(error):
            generator.close()
            self.node.get_logger().warning(f'Trajectory rejected; previous reference retained: {error}')

        def accept(prepared):
            try:
                pose = self._pose_from_state_in_frame(self.world_frame)
                current = None if pose is None else np.array([pose.position.x,pose.position.y,pose.position.z])
                if (current is None or np.linalg.norm(current-start_xyz)>.05
                        or (self.execution_gate is not None and not self.execution_gate.ready())
                        or self.vehicle_cart_traj is not previous_generator):
                    raise ValueError('feedback unavailable or start moved during calculation')
                generator.install_pose_calculation(prepared)
                validator = getattr(self,'vehicle_reference_validator',None)
                if not callable(validator):
                    raise ValueError('Vehicle timed-reference admission is unavailable')
                validator(generator)
                pose = self._pose_from_state_in_frame(self.world_frame)
                if pose is None or np.linalg.norm(np.array([pose.position.x,pose.position.y,pose.position.z])-start_xyz)>.05:
                    raise ValueError('start moved during trajectory validation')
                if self.authorize_motion():
                    self.vehicle_cart_traj = generator
                    self.motion_reference_revision = getattr(self,'motion_reference_revision',0)+1
                    self._reference_plan_id = f'{self.prefix}:vehicle:{self.motion_reference_revision}'
                    if self.planner is not None:
                        self.planner.planned_result = plan_result
                    previous_generator.close()
                    self.enable_planner_output()
                    self.node.get_logger().info(f'Trajectory accepted; planned heading={mode}; '
                        f'duration={generator.reference_sampler.duration:.3f}s')
            except (ValueError,RuntimeError) as error:
                reject(error)
        self._submit_planning_request('vehicle', dict(settings=settings,
            configurations=configurations, heading_mode=mode, angular_limits=angular,
            horizontal_resolution_m=self.ik_position_tolerance,
            motion_weights=defaults['motion_weights'],
            heading_preference_weight=defaults['heading_preference_weight']), accept)


    def _current_vehicle_velocity_world_nwu(self) -> np.ndarray:
        ned_velocity = np.asarray(self.ned_vel[:3], dtype=float)
        if ned_velocity.shape != (3,) or not np.all(np.isfinite(ned_velocity)):
            raise ValueError('measured vehicle velocity is invalid')

        map_velocity_nwu = np.array(
            [ned_velocity[0], -ned_velocity[1], -ned_velocity[2]],
            dtype=float,
        )
        velocity_msg = Vector3Stamped()
        velocity_msg.header.frame_id = self.map_frame
        velocity_msg.header.stamp = self.node.get_clock().now().to_msg()
        velocity_msg.vector.x = float(map_velocity_nwu[0])
        velocity_msg.vector.y = float(map_velocity_nwu[1])
        velocity_msg.vector.z = float(map_velocity_nwu[2])
        try:
            transform = self.tf_buffer.lookup_transform(
                self.world_frame,
                self.map_frame,
                rclpy.time.Time(),
            )
            velocity_world = do_transform_vector3(velocity_msg, transform)
        except TransformException as exc:
            raise ValueError(f'velocity transform {self.world_frame} <- {self.map_frame} unavailable') from exc

        result = np.array(
            [velocity_world.vector.x, velocity_world.vector.y, velocity_world.vector.z],
            dtype=float,
        )
        if not np.all(np.isfinite(result)):
            raise ValueError('transformed vehicle velocity is invalid')
        return result

    def plan_vehicle_trajectory_action(
        self,
        goal_pose,
        *,
        time_limit: float = 1.0,
        robot_collision_radius: float = 0.4,
        preempt_current: bool = True,
        dynamic_obstacle_prediction_speed: float = 0.0,
    ) -> bool:
        if not preempt_current and (getattr(self, "_planning_settle_timer", None) is not None
                                    or getattr(self, '_motion_calculation', None) is not None):
            return False
        if getattr(self, "scene_switch_hold", False):
            return False
        if self._replay_is_active():
            self.abrupt_planner_stop()
            self.node.get_logger().warn(
                f"Planner request ignored for {self.prefix}; CmdReplay is active."
            )
            return False
        if self.sim_reset_hold:
            self.node.get_logger().warn(
                f"Planner request ignored for {self.prefix}; simulation is held after reset."
            )
            return False
        self._navigation_epoch = getattr(self, "_navigation_epoch", 0) + 1
        self.node.get_logger().info(
            f"Planning motion with {self.planner_name} for {self.prefix} to target pose..."
        )
        pose_now = self._pose_from_state_in_frame(self.world_frame)
        if pose_now is None:
            self.node.get_logger().warn("Planner action request was not sent, current pose unavailable.")
            return False
        gate = getattr(self, 'execution_gate', None)
        was_authorized = gate is not None and gate.authorized
        if preempt_current:
            self.abrupt_planner_stop(publish_zero=False)
        self._accept_planner_results = True
        self._preserve_active_plan_on_failure = not preempt_current
        if preempt_current:
            self.hold_current_state_with_feedback(hold_arm=False)
            # Replanning an already controlled robot keeps its current hold.
            # A first plan from idle must still wait for a valid result.
            if was_authorized or (gate is not None and not gate.startup_paused and gate.ready()):
                # An explicit request on a live, idle plant first stabilizes its
                # current pose. Startup/reset physics stays paused until success.
                self.authorize_motion(reset_controller=not was_authorized)

        if preempt_current and gate is not None and not gate.startup_paused:
            return self._wait_for_planning_settle(
                copy.deepcopy(goal_pose), time_limit, robot_collision_radius,
                dynamic_obstacle_prediction_speed,
            )
        return self._send_vehicle_plan_from_current_state(
            goal_pose, time_limit, robot_collision_radius, dynamic_obstacle_prediction_speed,
        )

    def _cancel_planning_settle(self):
        timer = getattr(self, "_planning_settle_timer", None)
        self._planning_settle_timer = None
        if timer is not None:
            timer.cancel()
            self.node.destroy_timer(timer)

    def _wait_for_planning_settle(self, goal_pose, time_limit, radius, prediction_speed):
        """Brake under feedback before sampling a static planner's start state."""
        speed_limit = min(0.02, 0.025 / max(1.0, float(time_limit) + 0.5))
        planner_name = self.planner_name

        def settled():
            velocity = np.asarray(self.get_state().get("body_vel", []), dtype=float)
            return (velocity.shape == (6,) and np.all(np.isfinite(velocity))
                    and np.linalg.norm(velocity[:3]) <= speed_limit
                    and np.linalg.norm(velocity[3:]) <= 0.05)

        return self._wait_for_feedback_settle(
            lambda: self._send_vehicle_plan_from_current_state(
                goal_pose, time_limit, radius, prediction_speed),
            settled, lambda: not self.task_based_controller and self.planner_name == planner_name)

    def _wait_for_feedback_settle(self, submit, settled, still_valid):
        """One cancellable feedback-hold phase shared by static planners."""
        gate = self.execution_gate
        if not gate.authorized:
            self.node.get_logger().warn("Planning deferred request rejected: feedback hold unavailable.")
            return False
        self._accept_planner_results = False
        epoch = self._navigation_epoch
        started = time.monotonic()
        stable_since = None
        task_space = self.task_based_controller

        def check_settled():
            nonlocal stable_since
            if getattr(self, "_planning_settle_timer", None) is not timer:
                return  # A cancelled callback cannot submit an old request.
            if (epoch != self._navigation_epoch or not gate.authorized or self.sim_reset_hold
                    or getattr(self, "scene_switch_hold", False)
                    or self._replay_is_active() or self.task_based_controller != task_space
                    or self.control_mode != ControlMode.PLANNER
                    or not still_valid()):
                self._cancel_planning_settle()
                return
            now = time.monotonic()
            if now - started >= 10.0:
                self._cancel_planning_settle()
                self.node.get_logger().warn(
                    "Plan not sent: feedback did not settle within 10 s; feedback hold retained."
                )
                return
            if not gate.ready() or not settled():
                stable_since = None
                return
            if stable_since is None:
                stable_since = now
            if now - stable_since < 0.4:
                return
            self._cancel_planning_settle()
            self.node.get_logger().info("Feedback settled; capturing current planning start.")
            submit()

        self._cancel_planning_settle()
        timer = self.node.create_timer(0.05, check_settled)
        self._planning_settle_timer = timer
        self.node.get_logger().info("Waiting for feedback to settle before planning.")
        return True

    def _send_vehicle_plan_from_current_state(self, goal_pose, time_limit, robot_collision_radius,
                                              dynamic_obstacle_prediction_speed):
        pose_now = self._pose_from_state_in_frame(self.world_frame)
        if pose_now is None:
            self._accept_planner_results = False
            self.node.get_logger().warn("Planner action request was not sent, current pose unavailable.")
            return False
        self._accept_planner_results = True
        self.start_xyz, start_quat_wxyz_raw = self._pose_to_xyz_quat_wxyz(pose_now)

        goal_xyz, goal_quat_wxyz_raw = self._get_vehicle_goal_from_marker(goal_pose)
        self.start_quat_wxyz = yaw_only_quat_wxyz(start_quat_wxyz_raw)
        goal_quat_wxyz = yaw_only_quat_wxyz(goal_quat_wxyz_raw)

        self._log_plan_context(self.start_xyz, self.start_quat_wxyz, goal_xyz, goal_quat_wxyz)

        self._save_vehicle_goal_from_target(goal_xyz, goal_quat_wxyz)

        sent = self.planner_action_client.send_goal(
            robot_prefix=self.prefix,
            start_xyz=self.start_xyz,
            start_quat_wxyz=self.start_quat_wxyz,
            goal_xyz=goal_xyz,
            goal_quat_wxyz=goal_quat_wxyz,
            planner_name=self.planner_name,
            time_limit=float(time_limit),
            robot_collision_radius=float(robot_collision_radius),
            dynamic_obstacle_prediction_speed=max(0.0, float(dynamic_obstacle_prediction_speed)),
        )

        if sent:
            self.last_vehicle_goal_pose_world = copy.deepcopy(goal_pose)
            self.node.get_logger().info(
                f"Submitted planner action request for {self.prefix}"
            )
        else:
            self.node.get_logger().warn("Planner action request was not sent.")
            self._preserve_active_plan_on_failure = False
        return sent

    def planner_viz_callback(self):
        k_planner = self.planner
        if k_planner is None:
            return

        stamp_now = self.node.get_clock().now().to_msg()
        if self.sim_reset_hold:
            k_planner.clear_path(stamp_now, self.world_frame)
            return
        if self.task_based_controller:
            if self.control_mode == ControlMode.PLANNER and isinstance(k_planner.task_plan, dict):
                k_planner.update_task_plan_viz(stamp_now, self.world_frame)
            else:
                k_planner.clear_path(stamp_now, self.world_frame)
            return
        if isinstance(k_planner.task_plan, dict):
            k_planner.clear_path(stamp_now, self.world_frame)
        pr = None if k_planner.planned_result is None else dict(k_planner.planned_result)
        viz_plan = bool(pr and pr.get("is_success", False) and "xyz" in pr)

        if self.control_mode == ControlMode.PLANNER and viz_plan:
            k_planner.update_path_viz(
                stamp=stamp_now,
                frame_id=self.world_frame,
                xyz_np=pr["xyz"],
                step=3,
                wp_size=0.08,
                goal_size=0.14,
            )
        else:
            k_planner.clear_path(stamp_now, self.world_frame)


    def _publish_reference_markers(self, issued=None):
        """Publish one latest-only complete snapshot of the committed reference."""
        publisher = getattr(self, 'reference_markers', None)
        if publisher is None:
            return
        issued = issued if issued is not None else getattr(self, '_issued_reference', None)
        stamp = self.node.get_clock().now().to_msg()
        planner = getattr(self, 'planner', None)
        task = getattr(self, 'task_based_controller', False)
        trajectory = getattr(self, 'vehicle_cart_traj', None)
        visible = (issued is not None and issued.active and planner is not None
            and not self.sim_reset_hold and self.control_mode == ControlMode.PLANNER
            and ((task and getattr(self, '_whole_body_motion', None) is not None
                  and isinstance(planner.task_plan, dict))
                 or (not task and trajectory is not None and trajectory.active)))
        if not visible:
            publisher.clear(stamp)
            return
        ref = issued.reference
        sample_stamp = stamp_message(issued.reference_stamp_ns)
        world = ref.get('world_pose')
        if world is not None:
            pose = np.asarray(world)
            velocity = R.from_quat(pose[[4, 5, 6, 3]]).apply(
                np.asarray(ref['body_vel'][:3])*[1., -1., -1.])
            vehicle = dict(frame_id=self.world_frame, xyz=pose[:3], velocity=velocity,
                           sample_stamp=sample_stamp, size=.08)
        else:
            vehicle = dict(frame_id=self.map_frame, xyz=np.asarray(ref['pose'][:3])*[1., -1., -1.],
                velocity=np.asarray(ref['trajectory_direction'])*[1., -1., -1.],
                sample_stamp=sample_stamp, size=.08)
        tool = None
        if task and 'tool_pose' in ref and 'tool_velocity' in ref:
            tool = dict(frame_id=self.map_frame, xyz=np.asarray(ref['tool_pose'][:3]),
                        velocity=ref['tool_velocity'], sample_stamp=sample_stamp, size=.08)
        publisher.publish(stamp, vehicle=vehicle, tool=tool)

    def solve_inverse_kinematics_wrt_world_frame(self, target_world_endeffector_pose: Pose,
                                                *, target_admission=None):
        gate = getattr(self, 'execution_gate', None)
        if gate is not None and not gate.ready():
            self.node.get_logger().error('Task IK requires fresh feedback and active controllers')
            return False
        world_pose_now = self._pose_from_state_in_frame(self.world_frame)
        if world_pose_now is None:
            self.node.get_logger().warn("IK aborted, current world-frame vehicle pose is unavailable.")
            return False

        state = self.get_state()
        q = np.asarray(state.get("q", []), dtype=float).reshape(-1)
        if q.size == 0:
            self.node.get_logger().warn("IK aborted, manipulator joint state vector is empty.")
            return False

        if q.shape != self.ik_joint_lower.shape or not np.all(np.isfinite(q)):
            self.node.get_logger().error('Task IK rejected: invalid measured joint vector')
            return False

        p_now, rpy_now = PoseX.from_pose(
            xyz=np.array(
                [
                    world_pose_now.position.x,
                    world_pose_now.position.y,
                    world_pose_now.position.z,
                ],
                dtype=float,
            ),
            rot=np.array(
                [
                    world_pose_now.orientation.w,
                    world_pose_now.orientation.x,
                    world_pose_now.orientation.y,
                    world_pose_now.orientation.z,
                ],
                dtype=float,
            ),
            rot_rep="quat_wxyz",
            frame="NWU",
        ).get_pose(frame="NWU", rot_rep="euler_xyz")

        world_pose = np.concatenate([p_now, rpy_now]).astype(float)

        p_des = np.array(
            [
                target_world_endeffector_pose.position.x,
                target_world_endeffector_pose.position.y,
                target_world_endeffector_pose.position.z,
            ],
            dtype=float,
        )
        
        target_rot = PoseX.from_pose(
            xyz=np.array(
                [
                    target_world_endeffector_pose.position.x,
                    target_world_endeffector_pose.position.y,
                    target_world_endeffector_pose.position.z,
                ],
                dtype=float,
            ),
            rot=np.array(
                [
                    target_world_endeffector_pose.orientation.w,
                    target_world_endeffector_pose.orientation.x,
                    target_world_endeffector_pose.orientation.y,
                    target_world_endeffector_pose.orientation.z,
                ],
                dtype=float,
            ),
            rot_rep="quat_wxyz",
            frame="NWU",
        ).get_rot(frame="NWU", rot_rep="matrix")
        try:
            if not callable(getattr(self, "task_vehicle_bounds_provider", None)):
                raise ValueError("task vehicle bounds unavailable")
            target_rot = aligned_target_rotation(target_rot, self.ik_tool_axis)
            heading = target_rot[:, 2].copy() if self.ik_align_vehicle_heading else None
            request = WholeBodyIKRequest(
                q, world_pose, p_des, target_rot, ARM_DEFAULTS.base_T0_new,
                ARM_DEFAULTS.tipOffset, self.ik_joint_lower, self.ik_joint_upper,
                self.ik_position_tolerance, self.ik_orientation_tolerance,
                base_align_weight=self.ik_base_align_w,
                vehicle_heading=heading,
                **endpoint_policy_settings(self._ik_resource_directory,
                    joint_velocity=getattr(self, 'ik_joint_velocity', None)),
                vehicle_bounds=self.task_vehicle_bounds_provider())
        except (RuntimeError, ValueError) as error:
            self.node.get_logger().warn(f'Task IK rejected; previous targets retained: {error}')
            return False
        trace = TaskSolverDiagnostics(self, 'endpoint_ik')
        trace.emit('input', frame=self.world_frame, controller=getattr(self, 'controller_name', None),
            state_stamp_ns=getattr(self, '_state_stamp_ns', None),
            resource_directory=str(self._ik_resource_directory),
            measured_body_velocity_frd=state.get('body_vel'), measured_arm_velocity_edcb=state.get('dq'),
            previous_vehicle_command_map_ned_xyz_rpy_rad=getattr(self, 'pose_command', None),
            previous_arm_command_edcb_rad=self.arm.q_command,
            selected_marker_axis=self.ik_tool_axis, align_vehicle_heading=self.ik_align_vehicle_heading,
            marker_pose_world_xyz_quat_wxyz=[*p_des, target_world_endeffector_pose.orientation.w,
                target_world_endeffector_pose.orientation.x, target_world_endeffector_pose.orientation.y,
                target_world_endeffector_pose.orientation.z],
            start_vehicle_world_xyz_rpy_rad=request.world_pose, start_arm_edcb_rad=request.q,
            effective_tool_rotation_world=request.target_rotation, vehicle_heading_world=request.vehicle_heading,
            mount_xyz_rpy_rad=request.base, tip_xyz_rpy_rad=request.tip,
            arm_lower_rad=request.lower, arm_upper_rad=request.upper, vehicle_xyz_bounds=request.vehicle_bounds,
            position_tolerance_m=request.position_tolerance, orientation_tolerance_rad=request.orientation_tolerance,
            base_align_weight=request.base_align_weight, reference_tilt_bound_rad=request.max_vehicle_tilt,
            motion_scales=request.motion_scales, motion_weights=request.motion_weights)
        def accept(result):
            try:
                context = target_admission() if target_admission is not None else nullcontext()
                with context:
                    self._accept_task_ik(request, result, trace=trace)
            except (RuntimeError, ValueError) as error:
                trace.emit('rejected', warning=True, stage='admission', reason=str(error))
                self.node.get_logger().warn(f'Task IK rejected; previous targets retained: {error}')

        return self._submit_planning_request('endpoint',
            dict(solver_name=self.endpoint_ik_name, request=copy.deepcopy(request)),
            accept, timeout=10.,
            diagnostic_id=trace.request_id)

    def _accept_task_ik(self, request, result, *, trace=None):
        if trace is not None:
            trace.emit('solver_output', status=result.status, message=result.message,
                proposed_vehicle_world_xyz_rpy_rad=result.vehicle_pose, proposed_arm_edcb_rad=result.joints,
                diagnostics=result.diagnostics)
        try:
            if not result.success:
                raise ValueError(result.message)
            if self.execution_gate is not None and not self.execution_gate.ready():
                raise ValueError('feedback/controllers unavailable')
            x_world_next = np.asarray(result.vehicle_pose, dtype=float)
            q_next = np.asarray(result.joints, dtype=float)
            validate_pose_endpoint(request, x_world_next, q_next, self.fk_eval)
            validator = getattr(self, 'task_motion_validator', None)
            if validator is None:
                raise ValueError('task collision validator unavailable')
            current = self._pose_from_state_in_frame(self.world_frame)
            if current is None:
                raise ValueError('current world pose unavailable')
            validator([current.position.x, current.position.y, current.position.z], x_world_next[:3])
        except (RuntimeError, ValueError) as error:
            if trace is not None:
                trace.emit('rejected', warning=True, stage='admission', reason=str(error))
            self.node.get_logger().warn(f'Task IK rejected; previous targets retained: {error}')
            return

        pose_next = PoseX.from_pose(
            xyz=x_world_next[0:3],
            rot=x_world_next[3:6],
            rot_rep="euler_xyz",
            frame="NWU",
        )
        _, quat_wxyz = pose_next.get_pose(frame="NWU", rot_rep="quat_wxyz")
        res_map_ned = self.world_nwu_to_map_ned(
            xyz_world_nwu=x_world_next[0:3],
            quat_world_wxyz=quat_wxyz,
            warn_context=f"task world->map ({self.prefix})",
        )
        if res_map_ned is None:
            if trace is not None:
                trace.emit('rejected', warning=True, stage='command_conversion', reason='world-to-map frame conversion unavailable')
            self.node.get_logger().warn(
                "IK aborted, failed to convert world-frame command to map NED frame."
            )
            return 
        p_cmd_ned, rpy_cmd_ned = res_map_ned
        if not np.all(np.isfinite(np.r_[p_cmd_ned, rpy_cmd_ned])):
            if trace is not None:
                trace.emit('rejected', warning=True, stage='command_conversion', reason='nonfinite frame conversion')
            self.node.get_logger().warn('Task IK rejected: nonfinite frame conversion')
            return
        # Quaternion/frame conversion returns principal Euler angles, whereas
        # waypoint tracking and dynamics can accumulate multiple yaw turns.
        # This is a new endpoint, not a winding trajectory: lift its yaw onto
        # the nearest measured branch at acceptance (after the IK solve).
        measured_yaw = float(self.ned_pose[5])
        if not np.isfinite(measured_yaw):
            if trace is not None:
                trace.emit('rejected', warning=True, stage='command_conversion', reason='nonfinite measured yaw')
            self.node.get_logger().warn('Task IK rejected: nonfinite measured yaw')
            return
        rpy_cmd_ned = np.asarray(rpy_cmd_ned, dtype=float).copy()
        rpy_cmd_ned[2] = self.normalize_angle(float(rpy_cmd_ned[2]), measured_yaw)
        if not self.authorize_motion():
            if trace is not None:
                trace.emit('rejected', warning=True, stage='command_conversion', reason='execution gate denied motion')
            return
        self.enable_planner_output()
        self.motion_reference_revision = getattr(self, 'motion_reference_revision', 0) + 1
        self._reference_plan_id = (trace.request_id if trace is not None
                                   else f'{self.prefix}:endpoint:{self.motion_reference_revision}')
        self._vehicle_desired_pose_from_ik_ = pose_next.get_pose_as_Pose_msg()
        self.arm.q_command = q_next.tolist()
        self._clear_task_reference_derivatives()
        self.pose_command = [
            float(p_cmd_ned[0]),
            float(p_cmd_ned[1]),
            float(p_cmd_ned[2]),
            float(rpy_cmd_ned[0]),
            float(rpy_cmd_ned[1]),
            float(rpy_cmd_ned[2]),
        ]
        planner = getattr(self, 'planner', None)
        if planner is not None:
            planner.set_task_plan(x_world_next[None, :3],
                np.asarray(request.target_position, float).reshape(1, 3), timed=False)
        if trace is not None:
            trace.emit('accepted', command_vehicle_map_ned_xyz_rpy_rad=self.pose_command,
                       command_arm_edcb_rad=self.arm.q_command)

    def set_control_mode(self, mode: ControlMode):
        if mode == self.control_mode:
            return
        self.reset_vehicle_command_yaw_memory()
        if self.control_mode == ControlMode.REPLAY and mode != ControlMode.REPLAY:
            self._stop_replay_session_recording("mode_exit")
        if mode == ControlMode.PLANNER and self.control_mode == ControlMode.REPLAY_SETTLE:
            self.node.get_logger().warn(
                f"Planner mode ignored for {self.prefix}; CmdReplay uses replay mode."
            )
            return

        previous_mode = self.control_mode
        self._control_mode_epoch = getattr(self, '_control_mode_epoch', 0) + 1
        self._replay_reset_pending = False
        if (previous_mode in (ControlMode.REPLAY, ControlMode.REPLAY_SETTLE)
                and mode not in (ControlMode.REPLAY, ControlMode.REPLAY_SETTLE)):
            replay = self.controller_instance('CmdReplay')
            if replay is not None:
                replay.stop_playback()
            self._clear_replay_settle()
        self.control_mode = mode
        if mode == ControlMode.PLANNER and not self.sim_reset_hold:
            self._path_recording_enabled = True
        self._zero_teleop_commands()
        self.abrupt_planner_stop()
        if previous_mode == ControlMode.TELEOP and mode == ControlMode.PLANNER:
            state = self.get_state()
            if state['status'] == 'active':
                self.arm.q_command = np.asarray(state['q'], dtype=float)[:4].tolist()
                self._clear_task_reference_derivatives()
                if 'grasper_q' in state:
                    self.arm.grasp_command = float(np.asarray(state['grasper_q']).reshape(-1)[0])
                self._arm_feedback_hold = True
        notify = getattr(self, 'on_control_mode_changed', None)
        if notify is not None:
            notify()

    def enable_planner_output(self) -> None:
        self._planner_output_enabled = True

    def disable_planner_output(self) -> None:
        self._planner_output_enabled = False

    def _dynamic_obstacle_snapshot_for_recording(self):
        provider = getattr(self, "dynamic_obstacle_snapshot_provider", None)
        if not callable(provider):
            return None
        try:
            return provider()
        except Exception as exc:
            self.node.get_logger().warn(f"Failed to read dynamic obstacle snapshot for replay recording: {exc}")
            return None

    def _dynamic_obstacle_summary_for_recording(self, msg=None) -> tuple[int, str]:
        if msg is None:
            msg = self._dynamic_obstacle_snapshot_for_recording()
        obstacles = list(getattr(msg, "obstacles", []) or []) if msg is not None else []
        ids = []
        for index, obstacle in enumerate(obstacles):
            obstacle_id = str(getattr(obstacle, "id", "")).strip() or f"obstacle_{index}"
            ids.append(obstacle_id)
        return len(ids), ",".join(ids)

    def _publish_replay_record(self, event: str, **data) -> None:
        controller = self._replay_record_controller
        payload = dict(schema='simlab.replay_session.v1', event=event,
            session_id=self._replay_record_session_id, robot_prefix=self.prefix,
            replay_id=self._replay_record_participant,
            profile=getattr(controller, 'profile_name', ''),
            pass_index=self._replay_record_pass_index,
            stamp_ns=self.node.get_clock().now().nanoseconds, **data)
        encoded = encode_controller_record(payload)
        if event == 'sample':
            self._replay_record_publisher.publish(String(data=encoded))
        else:
            owner = getattr(self, 'recording_coordinator', None)
            records = getattr(owner, 'records', None)
            if (owner is not None and owner.session_id == self._replay_record_session_id
                    and records is not None):
                # Low-rate context is committed with the owning final batch;
                # publishing immediately before stop could race the ROS subscriber.
                if not records.record(json.loads(encoded)):
                    self.node.get_logger().warn('CmdReplay context transfer buffer is unavailable.')

    def _start_replay_session_recording(self, replay_controller, state: Dict) -> bool:
        """Wait for the shared owned MCAP before allowing a recorded pass to start."""
        owner = getattr(self, 'recording_coordinator', None)
        if owner is None:
            replay_controller.mark_reset_failed()
            self.node.get_logger().error('CmdReplay recording requires the backend recording owner.')
            return False
        participant = getattr(self, '_replay_record_participant', None)
        if participant is None:
            participant = f'{self.prefix}:{uuid.uuid4().hex}'
            self._replay_record_participant = participant
            self._replay_record_controller = replay_controller
            self._replay_record_pass_index = int(replay_controller._current_pass)+1
            self._replay_record_wait_started = time.monotonic()
        try:
            recording_status = owner.snapshot()
            if (self._replay_record_session_id is None
                    and recording_status.get('stop_requested') is True
                    and recording_status.get('state') != 'idle'
                    and not recording_status.get('error')):
                if time.monotonic()-self._replay_record_wait_started > 12:
                    raise RuntimeError('Previous recording did not finish within 12 seconds.')
                return False
            session_id, ready = owner.acquire_replay_recording(participant)
            if session_id is None:
                detail = owner.snapshot().get('error', '')
                raise RuntimeError('The shared recording session could not be acquired.'
                                   + (f' {detail}' if detail else ''))
            if self._replay_record_session_id not in (None, session_id):
                raise RuntimeError('The recording session changed before replay could start.')
            self._replay_record_session_id = session_id
            if not ready or self._replay_record_publisher.get_subscription_count() == 0:
                if time.monotonic()-self._replay_record_wait_started > 12:
                    raise RuntimeError('MCAP recording was not ready within 12 seconds.')
                return False
            if not self._replay_record_ready:
                self._replay_record_ready = True
                self._replay_last_recorded_sim_time = None
                self._publish_replay_record('start', sim_time_sec=float(state.get('sim_time', 0.0)),
                    reset_barrier=getattr(self, '_replay_reset_barrier', None),
                    vehicle_mode=replay_controller.vehicle_subsystem_mode(),
                    manipulator_mode=replay_controller.manipulator_subsystem_mode(),
                    feedback_controller=replay_controller.feedback_controller_name(),
                    initial_vehicle_pose=replay_controller.initial_vehicle_pose(),
                    initial_arm_position=replay_controller.initial_manipulator_position())
            return True
        except Exception as error:
            self.node.get_logger().error(f'CmdReplay recording admission failed: {error}')
            self._stop_replay_session_recording('recording_admission_failed')
            replay_controller.mark_reset_failed()
            return False

    def _record_replay_sample(
        self,
        replay_controller,
        state: Dict,
        cmd_body_wrench: Sequence[float],
        cmd_arm_tau: Sequence[float],
    ) -> None:
        if not getattr(self, '_replay_record_ready', False):
            return
        owner = getattr(self, 'recording_coordinator', None)
        if (owner is None or owner.session_id != self._replay_record_session_id
                or not owner.recorder_recording):
            self._stop_replay_session_recording('recording_session_ended')
            return
        if replay_controller is not self._replay_record_controller:
            return
        sim_time = float(state.get("sim_time", 0.0))
        if self._replay_last_recorded_sim_time is not None and sim_time <= self._replay_last_recorded_sim_time:
            return
        self._replay_last_recorded_sim_time = sim_time

        q = list(state.get("q", []))
        q.extend(list(state.get("grasper_q", [])))
        dq = list(state.get("dq", []))
        dq.extend(list(state.get("grasper_qdot", [])))
        ddq = list(state.get("ddq", []))
        ddq.extend(list(state.get("grasper_qddot", [])))
        effort = list(state.get("arm_effort", []))
        pose = list(state.get("pose", []))
        body_vel = list(state.get("body_vel", []))
        body_acc = list(state.get("body_acc", []))
        body_forces = list(state.get("body_forces", []))
        arm_cmd = list(cmd_arm_tau)
        vehicle_cmd = list(cmd_body_wrench)
        obstacle_count, obstacle_ids = self._dynamic_obstacle_summary_for_recording()
        sample_index = (
            replay_controller.current_sample_index()
            if hasattr(replay_controller, "current_sample_index")
            else None
        )
        q_ref = [0.0] * 5
        dq_ref = [0.0] * 5
        ddq_ref = [0.0] * 5
        target_pose = [0.0] * 6
        target_vel = [0.0] * 6
        target_acc = [0.0] * 6
        if sample_index is not None:
            if hasattr(replay_controller, "arm_reference_at"):
                q_ref, dq_ref, ddq_ref = replay_controller.arm_reference_at(sample_index)
            if hasattr(replay_controller, "vehicle_reference_at"):
                target_pose, target_vel, target_acc = replay_controller.vehicle_reference_at(sample_index)

        if replay_controller.manipulator_subsystem_mode() == "hold_initial":
            q_ref = replay_controller.initial_manipulator_position()
        if replay_controller.vehicle_subsystem_mode() == "hold_initial":
            target_pose = replay_controller.initial_vehicle_pose()

        def at(values, index, default=0.0):
            return float(values[index]) if index < len(values) else float(default)

        self._publish_replay_record(
            'sample', row=
            {
                "wall_time_sec": time.time(),
                "sim_time_sec": sim_time,
                "execution_time_sec": state.get("execution_time"),
                "replay_time_sec": float(getattr(replay_controller, "_sample_time_sec", 0.0)),
                "profile": getattr(replay_controller, "profile_name", ""),
                "pass_index": self._replay_record_pass_index,
                "dynamic_obstacle_count": obstacle_count,
                "dynamic_obstacle_ids": obstacle_ids,
                "q_alpha_axis_e": at(q, 0),
                "q_alpha_axis_d": at(q, 1),
                "q_alpha_axis_c": at(q, 2),
                "q_alpha_axis_b": at(q, 3),
                "q_alpha_axis_a": at(q, 4),
                "dq_alpha_axis_e": at(dq, 0),
                "dq_alpha_axis_d": at(dq, 1),
                "dq_alpha_axis_c": at(dq, 2),
                "dq_alpha_axis_b": at(dq, 3),
                "dq_alpha_axis_a": at(dq, 4),
                "ddq_alpha_axis_e": at(ddq, 0),
                "ddq_alpha_axis_d": at(ddq, 1),
                "ddq_alpha_axis_c": at(ddq, 2),
                "ddq_alpha_axis_b": at(ddq, 3),
                "ddq_alpha_axis_a": at(ddq, 4),
                "ref_alpha_axis_e": at(q_ref, 0),
                "ref_alpha_axis_d": at(q_ref, 1),
                "ref_alpha_axis_c": at(q_ref, 2),
                "ref_alpha_axis_b": at(q_ref, 3),
                "ref_alpha_axis_a": at(q_ref, 4),
                "dref_alpha_axis_e": at(dq_ref, 0),
                "dref_alpha_axis_d": at(dq_ref, 1),
                "dref_alpha_axis_c": at(dq_ref, 2),
                "dref_alpha_axis_b": at(dq_ref, 3),
                "dref_alpha_axis_a": at(dq_ref, 4),
                "ddref_alpha_axis_e": at(ddq_ref, 0),
                "ddref_alpha_axis_d": at(ddq_ref, 1),
                "ddref_alpha_axis_c": at(ddq_ref, 2),
                "ddref_alpha_axis_b": at(ddq_ref, 3),
                "ddref_alpha_axis_a": at(ddq_ref, 4),
                "effort_alpha_axis_e": at(effort, 0),
                "effort_alpha_axis_d": at(effort, 1),
                "effort_alpha_axis_c": at(effort, 2),
                "effort_alpha_axis_b": at(effort, 3),
                "effort_alpha_axis_a": at(effort, 4),
                "cmd_tau_axis_e": at(arm_cmd, 0),
                "cmd_tau_axis_d": at(arm_cmd, 1),
                "cmd_tau_axis_c": at(arm_cmd, 2),
                "cmd_tau_axis_b": at(arm_cmd, 3),
                "cmd_tau_axis_a": at(arm_cmd, 4),
                "vehicle_x": at(pose, 0),
                "vehicle_y": at(pose, 1),
                "vehicle_z": at(pose, 2),
                "vehicle_roll": at(pose, 3),
                "vehicle_pitch": at(pose, 4),
                "vehicle_yaw": at(pose, 5),
                "vehicle_u": at(body_vel, 0),
                "vehicle_v": at(body_vel, 1),
                "vehicle_w": at(body_vel, 2),
                "vehicle_p": at(body_vel, 3),
                "vehicle_q": at(body_vel, 4),
                "vehicle_r": at(body_vel, 5),
                "vehicle_du": at(body_acc, 0),
                "vehicle_dv": at(body_acc, 1),
                "vehicle_dw": at(body_acc, 2),
                "vehicle_dp": at(body_acc, 3),
                "vehicle_dq": at(body_acc, 4),
                "vehicle_dr": at(body_acc, 5),
                "target_vehicle_x": at(target_pose, 0),
                "target_vehicle_y": at(target_pose, 1),
                "target_vehicle_z": at(target_pose, 2),
                "target_vehicle_roll": at(target_pose, 3),
                "target_vehicle_pitch": at(target_pose, 4),
                "target_vehicle_yaw": at(target_pose, 5),
                "target_vehicle_u": at(target_vel, 0),
                "target_vehicle_v": at(target_vel, 1),
                "target_vehicle_w": at(target_vel, 2),
                "target_vehicle_p": at(target_vel, 3),
                "target_vehicle_q": at(target_vel, 4),
                "target_vehicle_r": at(target_vel, 5),
                "target_vehicle_du": at(target_acc, 0),
                "target_vehicle_dv": at(target_acc, 1),
                "target_vehicle_dw": at(target_acc, 2),
                "target_vehicle_dp": at(target_acc, 3),
                "target_vehicle_dq": at(target_acc, 4),
                "target_vehicle_dr": at(target_acc, 5),
                "wrench_vehicle_fx": at(body_forces, 0),
                "wrench_vehicle_fy": at(body_forces, 1),
                "wrench_vehicle_fz": at(body_forces, 2),
                "wrench_vehicle_tx": at(body_forces, 3),
                "wrench_vehicle_ty": at(body_forces, 4),
                "wrench_vehicle_tz": at(body_forces, 5),
                "cmd_vehicle_fx": at(vehicle_cmd, 0),
                "cmd_vehicle_fy": at(vehicle_cmd, 1),
                "cmd_vehicle_fz": at(vehicle_cmd, 2),
                "cmd_vehicle_tx": at(vehicle_cmd, 3),
                "cmd_vehicle_ty": at(vehicle_cmd, 4),
                "cmd_vehicle_tz": at(vehicle_cmd, 5),
                "payload_mass": float(state.get("arm_payload_mass", 0.0)),
                "gravity": float(state.get("arm_gravity", 0.0)),
            }
        )

    def _execution_clock_time(self, replay_controller, state):
        if getattr(replay_controller,'execution_clock',None) != 'paused_reset':
            return float(state['sim_time'])
        physical = state.get('execution_time')
        if physical is None or not np.isfinite(physical) or physical < 0:
            raise DisturbanceAdmissionError('Paused-reset clock requires native accumulated dynamics-time feedback')
        return float(physical)

    def _execution_origin_before_release(self, replay_controller, state):
        """Opt-in physical clock origin shared by nominal and disturbed trials."""
        if getattr(replay_controller,'execution_clock',None) != 'paused_reset':
            return float(state['sim_time'])
        existing = getattr(self,'_replay_paused_origin',None)
        if existing is not None:
            if existing['execution_id'] != getattr(replay_controller,'execution_id',''):
                raise DisturbanceAdmissionError('Execution identity changed without clearing its clock origin')
            epochs=getattr(self,'_state_epochs',{})
            if any(epochs.get(c) is None or epochs[c][0] != prior[0]
                   for c,prior in existing['state_epochs'].items()):
                raise DisturbanceAdmissionError('Simulator generation changed after execution origin was captured')
            return existing['origin_s']
        if not getattr(self,'_replay_record_ready',False):
            raise DisturbanceAdmissionError('Paused-reset clock requires ready MCAP recording')
        gate = getattr(self,'execution_gate',None)
        if (set(getattr(self,'simulated_components',())) != {'vehicle','manipulator'}
                or gate is None or set(gate.paused_components) != {'vehicle','manipulator'}
                or getattr(gate,'releasing',False)):
            raise DisturbanceAdmissionError('Execution clock must be captured before either component is released')
        stamp = getattr(self,'_state_stamp_ns',None)
        if stamp is None or int(stamp) <= 0:
            raise DisturbanceAdmissionError('Paused-reset clock requires an observed reset-state timestamp')
        origin = Robot._execution_clock_time(self,replay_controller,state)
        if not np.isfinite(origin):
            raise DisturbanceAdmissionError('Nonfinite paused-reset execution origin')
        epochs=getattr(self,'_state_epochs',{})
        if any(epochs.get(c) is None or len(epochs[c]) != 2 for c in ('vehicle','manipulator')):
            raise DisturbanceAdmissionError('Paused-reset clock requires observed reset generations')
        existing = dict(execution_id=getattr(replay_controller,'execution_id',''),origin_s=origin,
            reset_feedback_stamp_ns=int(stamp),
            native_vehicle_origin_s=origin,wall_sim_time_sec=float(state['sim_time']),
            state_epochs={c:tuple(epochs[c]) for c in ('vehicle','manipulator')})
        self._replay_paused_origin = existing
        self._publish_replay_record('execution_origin',**existing)
        return origin

    def _admit_execution_disturbance(self, replay_controller, state):
        """Keep recorded simulated motion paused until the CLI's action is armed.

        Profiles opt in explicitly; nominal and standalone disturbance operation
        retain their existing paths. The CLI learns the execution identity from
        the recorded waiting event and remains the sole action owner.
        """
        origin = self._execution_origin_before_release(replay_controller,state)
        settings = getattr(replay_controller, 'execution_disturbance', None)
        if not settings or settings.get('synchronized') is not True:
            return True, origin
        if getattr(replay_controller,'execution_clock',None) != 'paused_reset':
            raise DisturbanceAdmissionError('Synchronized disturbance requires the paused-reset execution clock')
        if set(getattr(self, 'simulated_components', ())) != {'vehicle','manipulator'}:
            raise DisturbanceAdmissionError('Synchronized disturbance requires a fully simulated robot')
        if not getattr(self, '_replay_record_ready', False):
            return False, None
        monitor = getattr(self, '_execution_disturbance_monitor', None)
        if monitor is None:
            monitor = DisturbanceExecutionMonitor(self.node,self.prefix,expected=settings,
                timeout_s=float(settings.get('timeout_s',15.)))
            self._execution_disturbance_monitor = monitor
        was_waiting = monitor.start.context is not None
        epochs=getattr(self,'_replay_paused_origin',{}).get('state_epochs',{})
        expected_generations=({'vehicle':int(epochs['vehicle'][0]),'arm':int(epochs['manipulator'][0])}
                              if epochs else None)
        context = monitor.begin(getattr(replay_controller,'execution_id',''),origin,expected_generations)
        if context is None:
            return False, None
        if not was_waiting:
            request = dict(schema='simlab.disturbance_execution_start.v1',**context.record(),
                profile=replay_controller.profile_name,
                pass_index=int(getattr(replay_controller,'_current_pass',0))+1,
                stamp_ns=self.node.get_clock().now().nanoseconds,
                reset_feedback_stamp_ns=getattr(self,'_replay_paused_origin',{}).get('reset_feedback_stamp_ns'),
                native_vehicle_origin_s=getattr(self,'_replay_paused_origin',{}).get('native_vehicle_origin_s'),
                expected_configuration=dict(settings))
            self._publish_replay_record('disturbance_waiting',**context.record(),
                                       expected_configuration=dict(settings))
            monitor.publish_request(request)
        was_armed = monitor.start.armed
        if not monitor.ready():
            return False, None
        if not was_armed:
            self._publish_replay_record('disturbance_armed',**context.record(),
                disturbance_session_id=monitor.start.session_id,
                initial_sequence=monitor.start.initial_sequence)
        return True, monitor.release()

    def _drain_replay_terminal_counters(self, replay_controller):
        """Keep normal recorded completion pending until both native ends exist."""
        if (getattr(replay_controller,'execution_clock',None) != 'paused_reset'
                or not getattr(self,'_replay_record_ready',False)):
            return True
        origin=getattr(self,'_replay_paused_origin',None)
        if origin is None or origin['execution_id'] != getattr(replay_controller,'execution_id',''):
            raise TerminalCounterError('Terminal counter drain lost its execution origin')
        epochs=origin['state_epochs']
        current=getattr(self,'_state_epochs',{})
        if any(current.get(c) is None or current[c][0] != epochs[c][0]
               for c in ('vehicle','manipulator')):
            raise TerminalCounterError('Simulator reset before terminal counter drain')
        drain=getattr(self,'_replay_terminal_drain',None)
        if drain is None:
            endpoint=origin['origin_s']+float(replay_controller.duration_sec)
            drain=DisturbanceTerminalDrain(self.node,self.prefix,
                {'vehicle':int(epochs['vehicle'][0]),'arm':int(epochs['manipulator'][0])},endpoint)
            self._replay_terminal_drain=drain
        if not drain.poll():
            return False
        if not drain.recorded:
            for component,data in drain.snapshots.items():
                self._publish_replay_record('disturbance_terminal_snapshot',component=component,
                    execution_id=origin['execution_id'],origin_s=origin['origin_s'],
                    assessed_duration_sec=float(replay_controller.duration_sec),data=data)
            drain.recorded=True
        return True

    def _close_replay_terminal_drain(self):
        drain=getattr(self,'_replay_terminal_drain',None)
        self._replay_terminal_drain=None
        if drain is not None:
            drain.close()

    def _close_execution_disturbance(self):
        monitor = getattr(self, '_execution_disturbance_monitor', None)
        self._execution_disturbance_monitor = None
        if monitor is not None:
            monitor.close()

    def _stop_replay_session_recording(self, reason: str) -> None:
        Robot._close_replay_terminal_drain(self)
        Robot._close_execution_disturbance(self)
        self._replay_paused_origin = None
        participant = getattr(self, '_replay_record_participant', None)
        session_id = getattr(self, '_replay_record_session_id', None)
        owner = getattr(self, 'recording_coordinator', None)
        try:
            if (getattr(self, '_replay_record_ready', False) and owner is not None
                    and owner.session_id == session_id and owner.recorder_recording):
                self._publish_replay_record('stop', reason=str(reason),
                    sim_time_sec=float(getattr(self, 'sim_time', 0.0)))
        finally:
            self._replay_record_participant = None
            self._replay_record_session_id = None
            self._replay_record_controller = None
            self._replay_record_pass_index = None
            self._replay_record_ready = False
            self._replay_record_wait_started = None
            self._replay_last_recorded_sim_time = None
            if participant is not None and owner is not None:
                owner.release_replay_recording(participant, session_id)

    def abrupt_planner_stop(self, *, publish_zero: bool = True):
        Robot._clear_whole_body_motion(self)
        self._reference_plan_id = ''
        Robot._cancel_planning_settle(self)
        Robot._cancel_motion_calculation(self)
        gate = getattr(self, 'execution_gate', None)
        if gate is not None:
            gate.stop()
        self._navigation_epoch = getattr(self, '_navigation_epoch', 0) + 1
        self.disable_planner_output()
        self._accept_planner_results = False
        self.planner_action_client.cancel_active_goal()
        self.final_goal_map_ned_6 = None
        self.last_vehicle_goal_pose_world = None
        if self.planner is not None:
            self.planner.planned_result = None
            stamp_now = self.node.get_clock().now().to_msg()
            self.planner.clear_path(stamp_now, self.world_frame)
            if getattr(self, 'reference_markers', None) is not None:
                self.reference_markers.clear(stamp_now)
        if self.vehicle_cart_traj is not None:
            self.vehicle_cart_traj.active = False
        self._zero_planner_commands()

        if publish_zero:
            self.publish_commands([0.0]*6, [0.0]*5)

    def stop_vehicle_plan_with_feedback_hold(self):
        """Cancel navigation while retaining an already active feedback hold."""
        gate = getattr(self, 'execution_gate', None)
        components = (tuple(gate.active_components - gate.paused_components)
                      if gate is not None and gate.authorized and not gate.releasing else ())
        self.abrupt_planner_stop(publish_zero=False)
        self.hold_current_state_with_feedback()
        if components:
            # authorize_motion rechecks feedback/controller readiness. Never
            # release startup/reset physics or grant a previously absent permit.
            self.authorize_motion(reset_controller=False, components=components)

    def close(self) -> None:
        if getattr(self, '_closed', False):
            return
        self._closed = True
        self._motion_calculation = None
        self._accept_planner_results = False
        generator, self.vehicle_cart_traj = self.vehicle_cart_traj, None
        client, self.planning_client = self.planning_client, None
        controller, self.ps4_controller = self.ps4_controller, None
        with ExitStack() as cleanup:
            if generator is not None:
                cleanup.callback(generator.close)
            if client is not None:
                cleanup.callback(client.close)
            cleanup.callback(self._cancel_planning_settle)
            cleanup.callback(self._stop_replay_session_recording, "shutdown")
            if controller is not None:
                controller.stop = True

    def set_sensor_noise(self, enabled: bool) -> bool:
        if not self.sensor_noise_client.service_is_ready():
            self.node.get_logger().warning(f"[{self.prefix}] Sensor-noise control requires a simulated vehicle with the updated plugin.")
            return False
        request = SetBool.Request()
        request.data = bool(enabled)
        future = self.sensor_noise_client.call_async(request)
        def finished(result):
            try:
                response = result.result()
                log = self.node.get_logger().info if response.success else self.node.get_logger().warning
                log(f"[{self.prefix}] {response.message}")
            except Exception as error:
                self.node.get_logger().warning(f"[{self.prefix}] Sensor-noise request failed: {error}")
        future.add_done_callback(finished)
        return True

    def reset_simulation(self) -> None:
        request = ResetSimUvms.Request()
        request.reset_manipulator = True
        request.reset_vehicle = True
        request.hold_commands = True
        request.use_manipulator_state = False
        request.use_vehicle_state = False
        gate = getattr(self, 'execution_gate', None)
        if gate is None:
            self.reset_simulation_with_state(request)
            return
        request.pause_dynamics = True
        def ready_after_reset():
            # Same idle state as initial startup, only after reset feedback has
            # arrived. Native command hold/physics pause remain until execution.
            gate.stop()
            gate.startup_paused = True
            gate.releasing = False
            self.sim_reset_hold = False
        self.reset_simulation_with_state(request, on_success=ready_after_reset)

    def prepare_replay_reset_request(self, request: ResetSimUvms.Request) -> bool:
        """Keep a simulated replay still through recording admission.

        Auto-start is authorized separately by the execution gate. A profile's
        legacy release setting must not allow motion while its bag is opening.
        Hardware and mixed-component requests keep their existing semantics.
        """
        simulated = getattr(self, 'simulated_components', ())
        self._replay_reset_barrier = None
        if (getattr(self, 'execution_gate', None) is None or 'real' in self.prefix
                or not isinstance(simulated, (tuple, list, set, frozenset))):
            return False
        requested = {part for part, enabled in (
            ('manipulator', request.reset_manipulator), ('vehicle', request.reset_vehicle)) if enabled}
        if not requested or not requested <= set(simulated):
            return False
        request.hold_commands = True
        request.pause_dynamics = True
        self._replay_reset_barrier = dict(hold_commands=True, pause_dynamics=True,
            components=sorted(requested),
            requested_vehicle_pose=list(request.vehicle_pose),
            requested_arm_position=list(request.manipulator_position))
        return True

    def reset_simulation_with_state(self, request: ResetSimUvms.Request, on_success=None, on_failure=None) -> None:
        self.motion_request_revision = getattr(self, 'motion_request_revision', 0) + 1
        previous_hold = self.sim_reset_hold
        self.sim_reset_hold = bool(request.hold_commands)
        self._reset_local_command_state()

        def _on_reset_success():
            gate = getattr(self, 'execution_gate', None)
            if (request.pause_dynamics and gate is not None
                    and getattr(self, 'control_mode', None) == ControlMode.REPLAY):
                # Feedback confirms reset completion, not permission to move.
                # Native physics remains paused until recording admission and
                # the normal, acknowledged gate release have both succeeded.
                gate.stop()
                gate.paused_components.update(part for part, enabled in (
                    ('manipulator', request.reset_manipulator),
                    ('vehicle', request.reset_vehicle)) if enabled)
                self.sim_reset_hold = False
            if not self.sim_reset_hold:
                self._path_recording_enabled = True
            if on_success is not None:
                on_success()

        def _on_reset_failure():
            self.sim_reset_hold = previous_hold
            if on_failure is not None:
                on_failure()

        pending = dict(after_stamp_ns=None, deadline=time.monotonic() + 10.0,
                       success=_on_reset_success, failure=_on_reset_failure)
        self._state_feedback_pending = pending

        def _await_reset_feedback():
            if self._state_feedback_pending is pending:
                pending['after_stamp_ns'] = self.node.get_clock().now().nanoseconds

        def _service_failed():
            if self._state_feedback_pending is pending:
                self._state_feedback_pending = None
                _on_reset_failure()

        self._call_reset_state_service(
            request=request,
            service_name=f"/{self.prefix}reset_sim_uvms",
            log_label=f"[{self.prefix}] state reset",
            on_success=_await_reset_feedback,
            on_failure=_service_failed,
        )

    def apply_sim_dynamics_from_reset_request(
        self,
        request: ResetSimUvms.Request,
        on_success=None,
        on_failure=None,
    ) -> None:
        if not (
            getattr(request, "set_manipulator_dynamics", False)
            or getattr(request, "set_vehicle_dynamics", False)
        ):
            if on_success is not None:
                on_success()
            return

        dynamics_request = SetSimDynamics.Request()
        dynamics_request.use_coupled_dynamics = bool(getattr(request, "use_coupled_dynamics", False))
        dynamics_request.set_manipulator_dynamics = bool(request.set_manipulator_dynamics)
        dynamics_request.manipulator = request.manipulator_dynamics
        dynamics_request.set_vehicle_dynamics = bool(request.set_vehicle_dynamics and "real" not in self.prefix)
        dynamics_request.vehicle = request.vehicle_dynamics

        service_name = f"/{self.prefix}set_sim_uvms_dynamics"
        if not self.set_sim_dynamics_client.wait_for_service(timeout_sec=0.2):
            self.node.get_logger().warn(
                f"[{self.prefix}] sim dynamics service {service_name} is not ready; "
                "continuing without simulator dynamics update."
            )
            if on_success is not None:
                on_success()
            return

        future = self.set_sim_dynamics_client.call_async(dynamics_request)

        def _done_callback(done_future) -> None:
            try:
                response = done_future.result()
            except Exception as exc:
                self.node.get_logger().error(f"[{self.prefix}] sim dynamics update failed: {exc}")
                if on_failure is not None:
                    on_failure()
                return

            if response is not None and response.success:
                self.node.get_logger().info(
                    f"[{self.prefix}] sim dynamics updated: {response.message}"
                )
                if on_success is not None:
                    on_success()
            else:
                message = "" if response is None else response.message
                self.node.get_logger().warn(
                    f"[{self.prefix}] sim dynamics update rejected before controller-settle: {message}"
                )
                if on_failure is not None:
                    on_failure()

        future.add_done_callback(_done_callback)

    def list_dynamics_profiles(self) -> list[str]:
        return list_robot_dynamics_profiles()

    def _apply_camera_profile_dynamics(
        self,
        camera_dynamics,
        profile_name: str,
        on_success=None,
        on_failure=None,
        required: bool = False,
    ) -> None:
        if camera_dynamics is None:
            if on_success is not None:
                on_success()
            return

        service_name = "/sim_camera_renderer_node/set_sim_camera_dynamics"
        if not self.camera_dynamics_client.wait_for_service(timeout_sec=0.2):
            self.node.get_logger().warn(f"camera dynamics service {service_name} is not ready.")
            if required and on_failure is not None:
                on_failure()
            elif not required and on_success is not None:
                on_success()
            return

        request = SetSimCameraDynamics.Request()
        request.camera = camera_dynamics
        future = self.camera_dynamics_client.call_async(request)

        def _done_callback(done_future) -> None:
            try:
                response = done_future.result()
            except Exception as exc:
                self.node.get_logger().error(f"camera profile settings from '{profile_name}' failed: {exc}")
                if required and on_failure is not None:
                    on_failure()
                elif not required and on_success is not None:
                    on_success()
                return

            if response is not None and response.success:
                self.node.get_logger().info(f"camera profile settings from '{profile_name}' applied.")
                if on_success is not None:
                    on_success()
                return

            message = "" if response is None else response.message
            self.node.get_logger().warn(f"camera profile settings from '{profile_name}' rejected: {message}")
            if required and on_failure is not None:
                on_failure()
            elif not required and on_success is not None:
                on_success()

        future.add_done_callback(_done_callback)

    def apply_dynamics_profile(self, profile_name: str, on_success=None, on_failure=None) -> None:
        profile = load_robot_dynamics_profile(profile_name, self.node)
        if not is_valid_robot_dynamics_profile(profile):
            if on_failure is not None:
                on_failure()
            return

        try:
            request = set_dynamics_request_from_profile(
                profile,
                include_vehicle=("real" not in self.prefix),
            )
            camera_dynamics = camera_dynamics_from_profile(profile)
        except Exception as exc:
            self.node.get_logger().error(f"[{self.prefix}] dynamics profile '{profile_name}' is invalid: {exc}")
            if on_failure is not None:
                on_failure()
            return

        if not (request.set_manipulator_dynamics or request.set_vehicle_dynamics):
            if camera_dynamics is not None:
                self._apply_camera_profile_dynamics(
                    camera_dynamics,
                    profile_name,
                    on_success=on_success,
                    on_failure=on_failure,
                    required=True,
                )
                return
            self.node.get_logger().warn(
                f"[{self.prefix}] dynamics profile '{profile_name}' has no applicable parameter sections."
            )
            if on_failure is not None:
                on_failure()
            return

        service_name = f"/{self.prefix}set_sim_uvms_dynamics"
        if not self.set_sim_dynamics_client.wait_for_service(timeout_sec=0.2):
            self.node.get_logger().warn(f"[{self.prefix}] dynamics service {service_name} is not ready.")
            if on_failure is not None:
                on_failure()
            return

        future = self.set_sim_dynamics_client.call_async(request)

        def _done_callback(done_future) -> None:
            try:
                response = done_future.result()
            except Exception as exc:
                self.node.get_logger().error(f"[{self.prefix}] dynamics profile '{profile_name}' failed: {exc}")
                if on_failure is not None:
                    on_failure()
                return

            if response is not None and response.success:
                self.active_dynamics_profile = str(profile_name)
                self.node.get_logger().info(
                    f"[{self.prefix}] dynamics profile '{profile_name}' applied: {response.message}"
                )
                self._apply_camera_profile_dynamics(
                    camera_dynamics,
                    profile_name,
                    on_success=on_success,
                    on_failure=on_failure,
                    required=False,
                )
                return

            message = "" if response is None else response.message
            self.node.get_logger().warn(
                f"[{self.prefix}] dynamics profile '{profile_name}' rejected: {message}"
            )
            if on_failure is not None:
                on_failure()

        future.add_done_callback(_done_callback)

    def cancel_simulation_release(self):
        """Cancel pending release and compensate even an unacknowledged request."""
        pending = getattr(self, '_state_feedback_pending', None)
        if pending is not None and pending.get('operation') == 'resume':
            self._state_feedback_pending = None
        transaction = getattr(self, '_release_transaction', None)
        if transaction is None:
            return
        self._release_transaction = None
        Robot.pause_simulation_on_fault(self)

    def release_simulation(self, on_success=None, on_failure=None, components=None) -> bool:
        gate = getattr(self, 'execution_gate', None)
        simulated = (gate.simulated_components if gate is not None
                     else getattr(self, 'simulated_components', ()))
        parts = set(simulated if components is None else components) & set(simulated)
        if (getattr(self, '_release_transaction', None) is not None
                or getattr(self, '_simulation_pause_pending', False)
                or getattr(self, '_state_feedback_pending', None) is not None):
            self.node.get_logger().warning('Simulation release rejected: another transition is pending')
            if on_failure is not None:
                on_failure()
            return False
        admitted = [True]
        transaction = object()
        self._release_transaction = transaction

        def late_release():
            # A timed-out/cancelled RPC may still execute at the server. Its
            # acknowledgement must trigger compensation, never authorization.
            Robot.pause_simulation_on_fault(self, force=True)

        def failed():
            admitted[0] = False
            if self._release_transaction is not transaction:
                return
            self._release_transaction = None
            if on_failure is not None:
                on_failure()
            Robot.pause_simulation_on_fault(self)

        epochs = getattr(self, '_state_epochs', {})
        before_epochs = {part: epochs.get(part) for part in parts}
        # The opted-in physical execution clock belongs to the vehicle. Start
        # that clock before releasing the arm, so arm motion cannot occur on
        # the recorded zero-time reset plateau. Legacy release order is kept.
        physical_origin = getattr(self, '_replay_paused_origin', None)
        order = (sorted(parts, key=lambda part: (part != 'vehicle', part))
                 if physical_origin is not None else sorted(parts))
        remaining = iter(order)
        def release_next():
            if self._release_transaction is not transaction:
                late_release()
                return
            part = next(remaining, None)
            if part is None:
                def state_ready():
                    if self._release_transaction is not transaction:
                        return
                    self._release_transaction = None
                    self.sim_reset_hold = False
                    if gate is not None:
                        gate.paused_components.difference_update(parts)
                    self._path_recording_enabled = True
                    if on_success is not None:
                        on_success()
                if not parts:
                    state_ready()
                else:
                    self._state_feedback_pending = dict(operation='resume',
                        after_stamp_ns=self.node.get_clock().now().nanoseconds,
                        after_epochs=before_epochs, deadline=time.monotonic()+.5,
                        success=state_ready, failure=failed)
                return
            self._call_uvms_service(
                client=self.release_sim_component_clients[part],
                service_name=f"/{self.prefix}release_sim_{part}",
                log_label=f"[{self.prefix}] release {part}",
                on_success=release_next, on_failure=failed,
                on_late_success=late_release)
        release_next()
        return admitted[0]

    def _reset_local_command_state(self) -> None:
        Robot._close_replay_terminal_drain(self)
        self._replay_paused_origin = None
        self.abrupt_planner_stop()
        clock = getattr(self, 'execution_clock', None)
        if clock is not None:
            clock.reset()
        self._control_tick = None
        self._issued_reference = None
        self._pending_issued_reference = None
        self._control_feedback_state = None
        self._reference_world_pose = None
        self._reference_stamp_ns = None
        self._path_recording_enabled = False
        self.clear_robot_path_history()
        if self.planner is not None:
            if getattr(self, 'reference_markers', None) is not None:
                self.reference_markers.clear(self.node.get_clock().now().to_msg())
        self._zero_teleop_commands()
        self.teleop_wrench_body_6 = [0.0] * 6
        self.teleop_arm_effort_5 = [0.0] * 5
        self._menu_grasper_effort = 0.0
        self._menu_grasper_until_sec = 0.0
        self.pose_command = [0.0] * 6
        self.body_vel_command = [0.0] * 6
        self.body_acc_command = [0.0] * 6
        self.arm.q_command = ARM_DEFAULTS.joint_home.tolist()
        self.arm.dq_command = np.zeros((4,), dtype=float).tolist()
        self.arm.ddq_command = np.zeros((4,), dtype=float).tolist()
        self.arm.close_grasper()

    def clear_robot_path_history(self) -> None:
        self.traj_path_poses = []
        self._last_path_pub_time = None
        clear_msg = Path()
        clear_msg.header.frame_id = self.map_frame
        self.trajectory_path_publisher.publish(clear_msg)

    def _call_uvms_service(self, client, service_name: str, log_label: str,
                           on_success=None, on_failure=None, on_late_success=None) -> None:
        # Never wait inside the control executor for discovery or a response.
        if not client.service_is_ready():
            self.node.get_logger().error(f"{log_label} failed: service {service_name} is not ready")
            if on_failure is not None:
                on_failure()
            return
        from rclpy.clock import Clock, ClockType
        done = False
        deadline = time.monotonic() + 2.0
        def finish_timer():
            # Callbacks are registered only after the deadline timer exists.
            timer.cancel()
            self.node.destroy_timer(timer)
        def expired():
            nonlocal done
            if done or time.monotonic() < deadline:
                return
            done = True
            finish_timer()
            self.node.get_logger().error(f"{log_label} failed: response timeout from {service_name}")
            if on_failure is not None:
                on_failure()
        try:
            future = client.call_async(Trigger.Request())
        except Exception as error:
            self.node.get_logger().error(f"{log_label} failed: {error}")
            if on_failure is not None:
                on_failure()
            return
        timer = self.node.create_timer(.1, expired, clock=Clock(clock_type=ClockType.STEADY_TIME))
        def response_ready(result):
            nonlocal done
            if not done and time.monotonic() >= deadline:
                expired()
            # Retain the response callback after timeout: cancelling a ROS
            # future does not cancel execution of the service on the server.
            try:
                response = result.result()
                success = response is not None and response.success
                message = response.message if response is not None else 'empty response'
            except Exception as error:
                success, message = False, str(error)
            if done:
                if success and on_late_success is not None:
                    on_late_success()
                return
            done = True
            finish_timer()
            if success:
                self.node.get_logger().info(f"{log_label} ok: {message}")
                if on_success is not None:
                    on_success()
            else:
                self.node.get_logger().error(f"{log_label} failed: {message}")
                if on_failure is not None:
                    on_failure()
        future.add_done_callback(response_ready)

    def _call_reset_state_service(
        self,
        request: ResetSimUvms.Request,
        service_name: str,
        log_label: str,
        on_success=None,
        on_failure=None,
    ) -> None:
        if not self.reset_sim_uvms_client.wait_for_service(timeout_sec=0.5):
            self.node.get_logger().warn(f"{log_label} skipped, service {service_name} is not ready.")
            if on_failure is not None:
                on_failure()
            return

        try:
            future = self.reset_sim_uvms_client.call_async(request)
        except Exception as exc:
            self.node.get_logger().error(f"{log_label} failed: {exc}")
            if on_failure is not None:
                on_failure()
            return

        def _done_callback(done_future) -> None:
            try:
                response = done_future.result()
                if response is None:
                    raise ValueError('empty reset response')
            except Exception as exc:
                self.node.get_logger().error(f"{log_label} failed: {exc}")
                if on_failure is not None:
                    on_failure()
                return
            if response.success:
                self.node.get_logger().info(f"{log_label} accepted: {response.message}")
                if on_success is not None:
                    on_success()
            else:
                self.node.get_logger().warn(f"{log_label} rejected: {response.message}")
                if on_failure is not None:
                    on_failure()

        future.add_done_callback(_done_callback)


    def _zero_teleop_commands(self):
        if hasattr(self, "controller_lock"):
            with self.controller_lock:
                self.rov_surge = self.rov_sway = self.rov_z = 0.0
                self.rov_roll = self.rov_pitch = self.rov_yaw = 0.0
                self.jointe = self.jointd = self.jointc = self.jointb = self.jointa = 0.0
                self._menu_grasper_effort = 0.0
                self._menu_grasper_until_sec = 0.0
                self.teleop_wrench_body_6 = [0.0] * 6
                self.teleop_arm_effort_5 = [0.0] * 5
                self._pending_mode_toggle = False
        else:
            self.teleop_wrench_body_6 = [0.0] * 6
            self.teleop_arm_effort_5 = [0.0] * 5

    def _zero_planner_commands(self):
        if self.control_mode == ControlMode.PLANNER:
            st = self.get_state()
            self.pose_command = np.asarray(st["pose"], dtype=float).tolist()
        else:
            self.pose_command = [0.0]*6
        self.body_vel_command = [0.0]*6
        self.body_acc_command = [0.0]*6

    def hold_pose_with_feedback(self, pose_ned_6: Sequence[float] | None = None, *, hold_arm: bool = True,
                                preserve_attitude: bool = False) -> None:
        """Hold a NED vehicle pose and current arm state with the selected feedback controller."""
        Robot._clear_whole_body_motion(self)
        # Vehicle-only replanning must preserve an independently requested arm goal.
        if hold_arm:
            self._arm_feedback_hold = True
        st = self.get_state()
        pose = np.asarray(st["pose"] if pose_ned_6 is None else pose_ned_6, dtype=float).copy()
        if pose.size != 6:
            self.node.get_logger().warn(
                f"Feedback hold target ignored for {self.prefix}; expected 6D vehicle pose, got {pose.size}."
            )
            pose = np.asarray(st["pose"], dtype=float).copy()
        if pose.size >= 5 and not preserve_attitude:
            pose[3] = 0.0  # roll
            pose[4] = 0.0  # pitch
        self.pose_command = pose.tolist()
        self.body_vel_command = [0.0] * 6
        self.body_acc_command = [0.0] * 6
        if hold_arm:
            self.arm.q_command = np.asarray(st["q"], dtype=float)[:4].tolist()
            self.arm.dq_command = np.zeros((4,), dtype=float).tolist()
            self.arm.ddq_command = np.zeros((4,), dtype=float).tolist()
        self.enable_planner_output()


    def hold_current_state_with_feedback(self, *, hold_arm: bool = True) -> None:
        """Hold measured state, optionally preserving independent arm references."""
        self.hold_pose_with_feedback(hold_arm=hold_arm)


    def control_loop_callback(self):
        """Observe the completed callback, including publication and observers.

        The record is committed only on exit, so in-cycle telemetry can report
        the previous completed callback without pretending it is this command's
        elapsed time. This is measured wall time, not a hard real-time guarantee.
        """
        started_ns = time.perf_counter_ns()
        previous_started_ns = getattr(self, '_control_cycle_started_perf_ns', None)
        self._control_cycle_started_perf_ns = started_ns
        self._control_cycle_sequence = getattr(self, '_control_cycle_sequence', 0) + 1
        sequence = self._control_cycle_sequence
        before = getattr(self, '_issued_reference', None)
        before_stamp_ns = getattr(before, 'command_stamp_ns', None)
        self._control_cycle_ros_entry_stamp_ns = None
        self._control_cycle_snapshot_stamp_ns = None
        self._control_cycle_feedback_stamp_ns = None
        self._control_cycle_model_selection_duration_ns = 0
        self._control_cycle_model_selection_calls = 0
        self._control_cycle_timing_in_progress = True
        raised = True
        try:
            # Class-qualified dispatch preserves lightweight Robot test doubles.
            Robot._run_control_cycle(self)
            raised = False
        finally:
            issued = getattr(self, '_issued_reference', None)
            issued_stamp_ns = getattr(issued, 'command_stamp_ns', None)
            newly_issued = issued_stamp_ns is not None and issued_stamp_ns != before_stamp_ns
            active = bool(newly_issued and getattr(issued, 'active', False))
            ended_ns = time.perf_counter_ns()
            elapsed_ns = ended_ns - started_ns
            budget_sec = 1.0 / 150.0
            self._completed_control_cycle_timing = dict(
                schema_version=1, sequence=sequence, clock='perf_counter_ns',
                started_perf_counter_ns=started_ns, completed_perf_counter_ns=ended_ns,
                callback_duration_sec=elapsed_ns / 1e9,
                start_to_start_interval_sec=((started_ns - previous_started_ns) / 1e9
                    if previous_started_ns is not None else None),
                budget_sec=budget_sec, callback_over_budget=elapsed_ns > budget_sec * 1e9,
                callback_ros_entry_stamp_ns=self._control_cycle_ros_entry_stamp_ns,
                control_snapshot_stamp_ns=self._control_cycle_snapshot_stamp_ns,
                feedback_stamp_ns=self._control_cycle_feedback_stamp_ns,
                command_stamp_ns=issued_stamp_ns if newly_issued else None,
                newly_issued_command=bool(newly_issued), active=active,
                paired_model_selection_duration_sec=self._control_cycle_model_selection_duration_ns / 1e9,
                paired_model_selection_calls=self._control_cycle_model_selection_calls,
                callback_raised=raised,
                scope='Callback entry through control path, publications, observers and cleanup; '
                      'excludes final timing-record construction and callback return. '
                      'Paired duration includes model evaluation and command selection, '
                      'not reference preparation or publication. No hard real-time guarantee.')
            self._control_cycle_timing_in_progress = False

    def _run_control_cycle(self):
        clock = getattr(self, 'execution_clock', None)
        if clock is None:
            self.execution_clock = clock = ExecutionClock(
                use_ros_time=getattr(self, '_control_uses_ros_time', False))
        ros_now_ns = self.node.get_clock().now().nanoseconds
        self._control_cycle_ros_entry_stamp_ns = ros_now_ns
        try:
            now = clock.now(ros_now_ns)
        except ValueError as error:
            Robot.stop_on_control_fault(self, error)
            # The old plan is revoked before accepting a new ROS-time epoch.
            # A reset must not leave the closed gate permanently clock-faulted.
            clock.reset()
            self._control_tick = None
            return
        previous = getattr(self, '_control_tick', None)
        self._control_tick = now
        if previous is None:
            return
        self._control_interval = now - previous
        self._control_ros_stamp_ns = ros_now_ns
        self._in_control_cycle = True
        self._pending_lyapunov = None
        self._pending_issued_reference = None
        self._control_feedback_state = None
        self._reference_world_pose = None
        self._reference_stamp_ns = ros_now_ns
        try:
            if not np.isfinite(self._control_interval) or self._control_interval <= 0:
                raise ValueError('controller clock did not advance')
            # Even newly queued feedback cannot justify integrating across an
            # executor outage longer than the feedback freshness budget.
            if self._control_interval > 0.5:
                raise ValueError('control callback gap exceeds 0.5s freshness budget')
            Robot._control_loop_impl(self)
        except Exception as error:
            # A controller/plugin failure must revoke output, not unwind the
            # executor and leave the node unable to send a stop.
            Robot.stop_on_control_fault(self, error)
        finally:
            self._in_control_cycle = False
            self._pending_lyapunov = None
            self._pending_issued_reference = None

    def stop_on_control_fault(self, reason):
        """A broken controller/stop callback must not suppress the native pause."""
        try:
            self.stop_execution()
        except Exception as error:
            gate = getattr(self, 'execution_gate', None)
            if gate is not None:
                gate.stop()
            self.node.get_logger().error(f'Control fault cleanup failed: {error}')
            try:
                self.publish_vehicle_and_arm([0.] * 6, [0.] * 5)
            except Exception as publish_error:
                self.node.get_logger().error(f'Fault zero-command publication failed: {publish_error}')
        try:
            Robot.pause_simulation_on_fault(self)
        except Exception as error:
            self.node.get_logger().error(f'Simulation fault pause failed: {error}')
        self.node.get_logger().error(f'Control cycle failed; motion stopped: {reason}')

    def pause_simulation_on_fault(self, *, force=False):
        """Freeze simulated components, keeping an acknowledged transition barrier."""
        gate = getattr(self, 'execution_gate', None)
        components = set(gate.simulated_components if gate is not None
                         else getattr(self, 'simulated_components', ()))
        if not components:
            return
        if getattr(self, '_simulation_pause_pending', False) and not force:
            return
        self._release_transaction = None
        token = object()
        self._simulation_pause_token = token
        self._simulation_pause_pending = True
        self.sim_reset_hold = True
        if gate is not None:
            gate.stop()
            gate.paused_components.update(components)
        pending = set(components)
        def acknowledged(part):
            if self._simulation_pause_token is not token:
                return
            pending.discard(part)
            if not pending:
                self._simulation_pause_pending = False
                # A reset owns its own feedback barrier. An older pause ack
                # must not clear that hold or authorize execution prematurely.
                if gate is not None and getattr(self, '_state_feedback_pending', None) is None:
                    self.sim_reset_hold = False
        for part in sorted(components):
            self._call_uvms_service(
                client=self.pause_sim_component_clients[part],
                service_name=f'/{self.prefix}pause_sim_{part}',
                log_label=f'[{self.prefix}] fault pause {part}',
                on_success=lambda part=part: acknowledged(part),
                on_late_success=lambda part=part: acknowledged(part))

    def _control_loop_impl(self):
        if getattr(self,"active_model_updating",False) or not getattr(self,"active_model_ready",True):
            self.publish_commands([0.0]*6,[0.0]*5)
            return
        self._replay_tracking_reference = None
        pending = getattr(self, '_state_feedback_pending', None)
        if pending is not None:
            self.publish_commands([0.0] * 6, [0.0] * 5)
            if time.monotonic() >= pending['deadline']:
                self._state_feedback_pending = None
                # Fail closed: absent state feedback must not release old
                # targets or start a replay against a stale observation.
                pending['failure']()
                self.sim_reset_hold = True
                self.node.get_logger().error(f"Simulation {pending.get('operation', 'reset')} timed out waiting for fresh state feedback")
            return
        last_received = getattr(self, '_last_state_received', None)
        feedback_unavailable = getattr(self, '_feedback_fault', False) or (
            last_received is not None and time.monotonic() - last_received > 0.5)
        if feedback_unavailable:
            gate = getattr(self, 'execution_gate', None)
            if gate is not None and not gate.authorized and not gate.releasing:
                self.publish_commands([0.0] * 6, [0.0] * 5)
                return
            now = time.monotonic()
            if getattr(self, '_feedback_stale_since', None) is None:
                self._feedback_stale_since = now
            # A synchronous planner can temporarily occupy the executor. Send
            # zero immediately, but let queued feedback run before cancelling.
            # Invalid samples have no grace period.
            if (not getattr(self, '_feedback_fault', False)
                    and now - self._feedback_stale_since < 0.5):
                self.publish_vehicle_and_arm([0.0] * 6, [0.0] * 5)
                return
            if not getattr(self, '_feedback_stop_applied', False):
                self.abrupt_planner_stop()
                self.cancel_replay_settle(mark_failed=True)
                self._zero_teleop_commands()
                self.teleop_wrench_body_6 = [0.0] * 6
                self.teleop_arm_effort_5 = [0.0] * 5
                self._menu_grasper_effort = 0.0
                self._menu_grasper_until_sec = 0.0
                controller = self.active_controller_instance()
                if controller is not None and hasattr(controller, 'mark_reset_failed'):
                    controller.mark_reset_failed()
                self._feedback_stop_applied = True
                Robot.pause_simulation_on_fault(self)
                self.node.get_logger().error(
                    f"[{self.prefix}] Feedback unavailable; motion cancelled. Replan after feedback recovers.")
            self.publish_commands([0.0] * 6, [0.0] * 5)
            return
        self._feedback_stop_applied = False
        self._feedback_stale_since = None
        state = dict(self.get_state())
        self._control_feedback_state = state
        self._control_feedback_stamp_ns = getattr(self, '_state_stamp_ns', None)
        # Plant sim_period describes a completed plant step (zero at reset).
        # Integrators/filters need the elapsed interval of this control loop.
        state['dt'] = self._control_interval
        state['control_time_ns'] = self.node.get_clock().now().nanoseconds
        self._control_cycle_snapshot_stamp_ns = state['control_time_ns']
        self._control_cycle_feedback_stamp_ns = self._control_feedback_stamp_ns
        if state["status"] != "active":
            return
        if self.sim_reset_hold:
            self.publish_commands([0.0] * 6, [0.0] * 5)
            return

        if self.control_mode == ControlMode.ARM_HOLD:
            self.publish_arm_hold(state)
            return

        if self.control_mode == ControlMode.TELEOP:
            # read teleop commands and publish
            wrench = getattr(self, "teleop_wrench_body_6", [0.0]*6)
            arm = getattr(self, "teleop_arm_effort_5", [0.0]*5)
            gate = getattr(self, 'execution_gate', None)
            requested = {part for part, command in (('vehicle', wrench), ('manipulator', arm))
                         if any(abs(x) > 0 for x in command)}
            # A rejected joystick action must be released before another attempt.
            # Readiness recovering cannot turn a held input into a new action.
            if getattr(self, '_teleop_wait_for_neutral', False):
                if requested:
                    self.publish_commands([0.0] * 6, [0.0] * 5)
                    return
                self._teleop_wait_for_neutral = False
            if gate is not None and requested and (
                    not gate.authorized or not requested <= gate.active_components):
                if not self.authorize_motion(components=requested):
                    self._teleop_wait_for_neutral = True
                    self.publish_commands([0.0] * 6, [0.0] * 5)
                    return
            self.publish_commands(wrench, arm)
            return

        if self.control_mode == ControlMode.REPLAY_SETTLE:
            gate = getattr(self, 'execution_gate', None)
            if gate is not None and not gate.allows_output():
                self.publish_commands([0.0] * 6, [0.0] * 5)
                return
            replay_controller = self._replay_settle_controller
            arm_target = self._replay_settle_arm_target
            vehicle_target = self._replay_settle_vehicle_target
            if replay_controller is None or arm_target is None or vehicle_target is None:
                self.node.get_logger().warn(
                    f"Replay controller settle missing target/controller for {self.prefix}; returning to replay idle."
                )
                self._clear_replay_settle()
                self._return_to_replay_after_settle_failure(replay_controller)
                self.publish_commands([0.0] * 6, [0.0] * 5)
                return

            sim_time = float(state["sim_time"])
            if self._replay_settle_started_sim_time is None:
                self._replay_settle_started_sim_time = sim_time

            timeout_sec = float(self._replay_settle_config.get("timeout_sec", 20.0))
            elapsed_sec = max(0.0, sim_time - self._replay_settle_started_sim_time)
            settled, detail = self._replay_settle_is_done(state)
            if settled:
                spec = self._controllers.get("CmdReplay")
                if spec is None:
                    self.node.get_logger().error(f"CmdReplay controller missing for {self.prefix}.")
                    self._clear_replay_settle()
                    self._return_to_replay_after_settle_failure(replay_controller)
                    self.publish_commands([0.0] * 6, [0.0] * 5)
                    return

                self.vehicle_controller_fn = spec.vehicle_fn
                self.arm_controller_fn = spec.arm_fn
                self.controller_name = "CmdReplay"
                self.set_control_mode(ControlMode.REPLAY)
                replay_controller.mark_reset_succeeded()
                self._clear_replay_settle()
                self.node.get_logger().info(
                    f"Replay controller settle complete for {self.prefix}; {detail}."
                )
                self.publish_commands([0.0] * 6, [0.0] * 5)
                return

            if elapsed_sec >= timeout_sec:
                self._clear_replay_settle()
                self._return_to_replay_after_settle_failure(replay_controller)
                self.node.get_logger().warn(
                    f"Replay controller settle timed out for {self.prefix} after {elapsed_sec:.2f}s; {detail}."
                )
                self.publish_commands([0.0] * 6, [0.0] * 5)
                return

            active_controller = self.active_controller_instance()
            if active_controller is not None and hasattr(active_controller, "set_sim_time"):
                active_controller.set_sim_time(sim_time)

            self.pose_command = np.asarray(vehicle_target, dtype=float).tolist()
            self.body_vel_command = [0.0] * 6
            self.body_acc_command = [0.0] * 6
            self.arm.q_command = np.asarray(arm_target[:4], dtype=float).tolist()
            self.arm.dq_command = [0.0] * 4
            self.arm.ddq_command = [0.0] * 4

            veh_state_vec = np.array(list(state["pose"]) + list(state["body_vel"]), dtype=float)
            target_ned_pose = self.continuous_vehicle_reference_pose(
                self.pose_command,
                fallback_yaw=state["pose"][5],
            )
            self.pose_command = target_ned_pose.tolist()
            target_body_vel = np.asarray(self.body_vel_command, dtype=float)
            target_body_acc = np.asarray(self.body_acc_command, dtype=float)
            q_ref = np.asarray(arm_target, dtype=float).tolist()
            dq_ref = [0.0] * 5
            ddq_ref = [0.0] * 5

            cmd_body_wrench, cmd_arm_tau = self._paired_control(
                self.vehicle_controller_fn, self.arm_controller_fn,
                vehicle=dict(state=veh_state_vec, target_pos=target_ned_pose,
                             target_vel=target_body_vel, target_acc=target_body_acc),
                arm=dict(q=list(state['q'])+list(state['grasper_q']),
                         q_dot=list(state['dq'])+list(state['grasper_qdot']),
                         q_ref=q_ref, dq_ref=dq_ref, ddq_ref=ddq_ref),
                dt=state['dt'], feedback=state)

            components = self.replay_components(replay_controller)
            self.publish_commands(
                np.asarray(cmd_body_wrench, float).tolist() if 'vehicle' in components else [0.] * 6,
                np.asarray(cmd_arm_tau, float).tolist() if 'manipulator' in components else [0.] * 5,
            )
            return

        if self.control_mode == ControlMode.REPLAY:
            active_controller = self.active_controller_instance()
            if active_controller is None or not hasattr(active_controller, "set_sim_time"):
                self.publish_commands([0.0] * 6, [0.0] * 5)
                return

            active_controller.set_sim_time(self._execution_clock_time(active_controller,state))
            if (
                hasattr(active_controller, "has_pending_auto_start")
                and active_controller.has_pending_auto_start()
                and hasattr(active_controller, "start_playback")
            ):
                feedback = self.controller_instance(active_controller.feedback_controller_name())
                needs_feedback = any(mode in ('track_reference', 'hold_initial') for mode in (
                    active_controller.vehicle_subsystem_mode(),
                    active_controller.manipulator_subsystem_mode()))
                if needs_feedback and (feedback is None or self._controller_is_replay(feedback)):
                    active_controller.mark_reset_failed()
                    self.node.get_logger().error('Replay rejected: requested feedback controller unavailable')
                    self.publish_commands([0.0] * 6, [0.0] * 5)
                    return
                if (hasattr(active_controller, "recording_enabled")
                        and active_controller.recording_enabled()
                        and not self._start_replay_session_recording(active_controller, state)):
                    self.publish_commands([0.0] * 6, [0.0] * 5)
                    return
                disturbance_ready, execution_origin = self._admit_execution_disturbance(active_controller,state)
                if not disturbance_ready:
                    self.publish_commands([0.0] * 6, [0.0] * 5)
                    return
                if needs_feedback and not getattr(self, '_hold_after_arm_replay', False):
                    feedback.reset_controller_state()
                self.performance_metrics.reset()
                if not self.authorize_motion(components=self.replay_components(active_controller)):
                    self.publish_commands([0.0] * 6, [0.0] * 5)
                    return
                gate = getattr(self, 'execution_gate', None)
                if gate is not None and not gate.allows_output():
                    self.publish_commands([0.0] * 6, [0.0] * 5)
                    return
                if not active_controller.start_playback(sim_time_sec=execution_origin):
                    self._stop_replay_session_recording('playback_start_failed')
                elif getattr(active_controller,'execution_clock',None) == 'paused_reset':
                    # Physics may have advanced while release acknowledgements
                    # arrived. Reference time remains elapsed since the paused
                    # origin, rather than assigning this first issued sample t=0.
                    active_controller.set_sim_time(self._execution_clock_time(active_controller,state))

            if (not getattr(active_controller, "enabled", False)
                    and getattr(self, "_replay_terminal_drain", None) is None):
                self.publish_commands([0.0] * 6, [0.0] * 5)
                return

            gate = getattr(self, 'execution_gate', None)
            if gate is not None and not gate.allows_output():
                self.publish_commands([0.0] * 6, [0.0] * 5)
                return

            sample_index = (
                active_controller.current_sample_index()
                if hasattr(active_controller, "current_sample_index")
                else None
            )
            if (getattr(self, '_hold_after_arm_replay', False)
                    and active_controller.playback_status() == 'complete'):
                if not self._drain_replay_terminal_counters(active_controller):
                    self.publish_commands([0.0] * 6, [0.0] * 5)
                    return
                self._stop_replay_session_recording('complete')
                self.start_arm_hold(active_controller.feedback_controller_name(),
                                    self._arm_replay_final_target)
                self.publish_arm_hold(state)
                return
            if (
                hasattr(active_controller, "needs_repeat_reset")
                and active_controller.needs_repeat_reset()
                and hasattr(active_controller, "consume_repeat_reset_request")
            ):
                if not self._drain_replay_terminal_counters(active_controller):
                    self.publish_commands([0.0] * 6, [0.0] * 5)
                    return
                self._stop_replay_session_recording("pass_complete")
                active_controller.consume_repeat_reset_request()
                request = active_controller.build_reset_request()
                Robot.prepare_replay_reset_request(self, request)
                def _fail_repeat_reset():
                    active_controller.mark_reset_failed()
                    self.publish_commands([0.0] * 6, [0.0] * 5)

                if hasattr(active_controller, "reset_mode") and active_controller.reset_mode() == "controller_settle":
                    self.apply_sim_dynamics_from_reset_request(
                        request,
                        on_success=lambda: self.start_replay_controller_settle(active_controller),
                        on_failure=_fail_repeat_reset,
                    )
                    self.publish_commands([0.0] * 6, [0.0] * 5)
                    return

                def _arm_next_pass():
                    self.set_control_mode(ControlMode.REPLAY)
                    active_controller.mark_reset_succeeded()

                self.reset_simulation_with_state(
                    request,
                    on_success=_arm_next_pass,
                    on_failure=_fail_repeat_reset,
                )
                self.publish_commands([0.0] * 6, [0.0] * 5)
                return

            if sample_index is None:
                self.publish_commands([0.0] * 6, [0.0] * 5)
                if (active_controller.playback_status() == "complete"
                        and not self._drain_replay_terminal_counters(active_controller)):
                    return
                self._stop_replay_session_recording(active_controller.playback_status())
                return

            feedback_controller_name = (
                active_controller.feedback_controller_name()
                if hasattr(active_controller, "feedback_controller_name")
                else "PID"
            )
            feedback_spec = self._controllers.get(feedback_controller_name)

            vehicle_mode = (
                active_controller.vehicle_subsystem_mode()
                if hasattr(active_controller, "vehicle_subsystem_mode")
                else "replay_command"
            )
            manipulator_mode = (
                active_controller.manipulator_subsystem_mode()
                if hasattr(active_controller, "manipulator_subsystem_mode")
                else "replay_command"
            )
            if feedback_spec is None and any(mode in ('track_reference', 'hold_initial')
                                             for mode in (vehicle_mode, manipulator_mode)):
                active_controller.mark_reset_failed()
                self.node.get_logger().error('Replay rejected: requested feedback controller unavailable')
                self.publish_commands([0.0] * 6, [0.0] * 5)
                return

            veh_state_vec = np.array(list(state["pose"]) + list(state["body_vel"]), dtype=float)
            paired_commands = None
            owner = getattr(feedback_spec.vehicle_fn, '__self__', None) if feedback_spec else None
            if owner is not None and callable(getattr(owner, 'whole_body_controller', None)):
                if not all(mode in ('track_reference', 'hold_initial')
                           for mode in (vehicle_mode, manipulator_mode)):
                    raise ValueError('Combined feedback requires vehicle and arm references together')
                if vehicle_mode == 'track_reference':
                    vp, vv, va = active_controller.vehicle_reference_at(sample_index)
                else:
                    vp, vv, va = active_controller.initial_vehicle_pose(), np.zeros(6), np.zeros(6)
                if manipulator_mode == 'track_reference':
                    aq, av, aa = active_controller.arm_reference_at(sample_index)
                else:
                    aq, av, aa = active_controller.initial_manipulator_position(), np.zeros(5), np.zeros(5)
                vp = self.continuous_vehicle_reference_pose(vp, fallback_yaw=state['pose'][5])
                target_pos, target_vel, target_acc = vp, vv, va
                q_ref, dq_ref, ddq_ref = aq, av, aa
                paired_commands = self._paired_control(feedback_spec.vehicle_fn, feedback_spec.arm_fn,
                    vehicle=dict(state=veh_state_vec, target_pos=vp, target_vel=vv, target_acc=va),
                    arm=dict(q=list(state['q'])+list(state['grasper_q']),
                        q_dot=list(state['dq'])+list(state['grasper_qdot']),
                        q_ref=aq, dq_ref=av, ddq_ref=aa), dt=state['dt'], feedback=state)
            if paired_commands is not None:
                cmd_body_wrench = paired_commands[0]
            elif vehicle_mode == "replay_command":
                cmd_body_wrench = active_controller.vehicle_command_at(sample_index)
            elif vehicle_mode == "track_reference" and feedback_spec is not None:
                target_pos, target_vel, target_acc = active_controller.vehicle_reference_at(sample_index)
                target_pos = self.continuous_vehicle_reference_pose(
                    target_pos,
                    fallback_yaw=state["pose"][5],
                )
                cmd_body_wrench = feedback_spec.vehicle_fn(
                    state=veh_state_vec,
                    target_pos=target_pos,
                    target_vel=np.asarray(target_vel, dtype=float),
                    target_acc=np.asarray(target_acc, dtype=float),
                    dt=state["dt"],
                feedback=state,
            )
            elif vehicle_mode == "hold_initial" and feedback_spec is not None:
                target_pos = self.continuous_vehicle_reference_pose(
                    active_controller.initial_vehicle_pose(),
                    fallback_yaw=state["pose"][5],
                )
                cmd_body_wrench = feedback_spec.vehicle_fn(
                    state=veh_state_vec,
                    target_pos=target_pos,
                    target_vel=np.zeros(6, dtype=float),
                    target_acc=np.zeros(6, dtype=float),
                    dt=state["dt"],
                feedback=state,
            )
            else:
                cmd_body_wrench = np.zeros(6, dtype=float)

            if paired_commands is not None:
                cmd_arm_tau = paired_commands[1]
            elif manipulator_mode == "replay_command":
                cmd_arm_tau = active_controller.arm_command_at(sample_index)
            elif manipulator_mode == "track_reference" and feedback_spec is not None:
                q_ref, dq_ref, ddq_ref = active_controller.arm_reference_at(sample_index)
                cmd_arm_tau = feedback_spec.arm_fn(
                    q=list(state["q"]) + list(state["grasper_q"]),
                    q_dot=list(state["dq"]) + list(state["grasper_qdot"]),
                    q_ref=np.asarray(q_ref, dtype=float).tolist(),
                    dq_ref=np.asarray(dq_ref, dtype=float).tolist(),
                    ddq_ref=np.asarray(ddq_ref, dtype=float).tolist(),
                    dt=state["dt"],
                feedback=state,
            )
            elif manipulator_mode == "hold_initial" and feedback_spec is not None:
                q_ref = active_controller.initial_manipulator_position()
                cmd_arm_tau = feedback_spec.arm_fn(
                    q=list(state["q"]) + list(state["grasper_q"]),
                    q_dot=list(state["dq"]) + list(state["grasper_qdot"]),
                    q_ref=q_ref,
                    dq_ref=[0.0] * 5,
                    ddq_ref=[0.0] * 5,
                    dt=state["dt"],
                feedback=state,
            )
            else:
                cmd_arm_tau = np.zeros(5, dtype=float)
            if (feedback_spec is not None
                    and vehicle_mode in ('track_reference', 'hold_initial')
                    and manipulator_mode in ('track_reference', 'hold_initial')):
                self._replay_tracking_reference = dict(
                    pose=np.asarray(target_pos, dtype=float).copy(),
                    body_vel=np.asarray(target_vel if vehicle_mode == 'track_reference' else np.zeros(6)).copy(),
                    body_acc=np.asarray(target_acc if vehicle_mode == 'track_reference' else np.zeros(6)).copy(),
                    q=np.asarray(q_ref, dtype=float).copy(),
                    dq=np.asarray(dq_ref if manipulator_mode == 'track_reference' else np.zeros(5)).copy(),
                    ddq=np.asarray(ddq_ref if manipulator_mode == 'track_reference' else np.zeros(5)).copy(),
                    trajectory_direction=np.zeros(3))
                tool_sampler = getattr(active_controller, 'tool_reference_at', None)
                if (vehicle_mode == manipulator_mode == 'track_reference' and callable(tool_sampler)):
                    tool = tool_sampler(sample_index)
                    if tool is not None:
                        self._replay_tracking_reference['tool_pose'] = tool[0]
                        self._replay_tracking_reference['tool_velocity'] = tool[1]
            # Command/zero-command playback has no pose reference: do not invent
            # one from measured state or leak a previous planner target.
            if (getattr(active_controller, "enabled", False)
                    and feedback_spec is not None
                    and vehicle_mode in ("track_reference", "hold_initial")
                    and manipulator_mode in ("track_reference", "hold_initial")):
                reference_pose = PoseX.from_pose(
                    xyz=np.asarray(target_pos[:3], dtype=float),
                    rot=np.asarray(target_pos[3:6], dtype=float),
                    rot_rep="euler_xyz", frame="NED",
                ).get_pose_as_Pose_msg(frame="NWU")
                world_reference = self.try_transform_pose(
                    pose_in_source=reference_pose, target_frame=self.world_frame,
                    source_frame=self.map_frame, warn_context=f"replay reference ({self.prefix})",
                )
                if world_reference is not None:
                    self._reference_world_pose = np.r_[self._pose_to_xyz_quat_wxyz(world_reference)]
                    self._reference_stamp_ns = self.node.get_clock().now().nanoseconds
            self._pending_issued_reference = Robot._capture_issued_reference(self)


            self.publish_commands(
                np.asarray(cmd_body_wrench, float).tolist(),
                np.asarray(cmd_arm_tau, float).tolist(),
            )
            if (
                getattr(active_controller, "enabled", False)
                and hasattr(active_controller, "recording_enabled")
                and active_controller.recording_enabled()
            ):
                self._record_replay_sample(
                    active_controller,
                    state,
                    cmd_body_wrench,
                    cmd_arm_tau,
                )
            if hasattr(active_controller, "playback_status") and active_controller.playback_status() in (
                "complete",
                "error",
                "stopped",
                "no_csv",
            ):
                self._stop_replay_session_recording(active_controller.playback_status())
            return

        if self.control_mode == ControlMode.PLANNER:
            gate = getattr(self, 'execution_gate', None)
            if getattr(self, '_pending_whole_body_reference', None) is not None:
                from simlab.reference_execution import advance_reference
                advance_reference(self, state)
            if gate is not None and not gate.allows_output():
                self.publish_commands([0.0] * 6, [0.0] * 5)
                return
            if not getattr(self, "_planner_output_enabled", False):
                self.publish_commands([0.0] * 6, [0.0] * 5)
                return
            from simlab.reference_execution import advance_reference
            advance_reference(self, state)
            active_controller = self.active_controller_instance()
            if active_controller is not None and hasattr(active_controller, "set_sim_time"):
                active_controller.set_sim_time(self._execution_clock_time(active_controller,state))

            # Freeze controller inputs before either controller or observer runs.
            if getattr(self,'_reference_world_pose',None) is None:
                pose = PoseX.from_pose(xyz=self.pose_command[:3],rot=self.pose_command[3:],
                    rot_rep='euler_xyz',frame='NED').get_pose_as_Pose_msg(frame='NWU')
                world = self.try_transform_pose(pose_in_source=pose,target_frame=self.world_frame,
                    source_frame=self.map_frame,warn_context=f'control reference ({self.prefix})')
                if world is not None:
                    self._reference_world_pose = np.r_[self._pose_to_xyz_quat_wxyz(world)]
            self._pending_issued_reference = Robot._capture_issued_reference(self)
            reference = self._pending_issued_reference.reference
            veh_state_vec = np.r_[state['pose'],state['body_vel']]
            cmd_body_wrench, cmd_arm_tau = self._paired_control(
                self.vehicle_controller_fn, self.arm_controller_fn,
                vehicle=dict(state=veh_state_vec, target_pos=np.asarray(reference['pose']),
                    target_vel=np.asarray(reference['body_vel']), target_acc=np.asarray(reference['body_acc'])),
                arm=dict(q=list(state['q'])+list(state['grasper_q']),
                    q_dot=list(state['dq'])+list(state['grasper_qdot']),
                    q_ref=list(reference['q']), dq_ref=list(reference['dq']), ddq_ref=list(reference['ddq'])),
                dt=state['dt'], feedback=state)
            self.publish_commands(np.asarray(cmd_body_wrench,float).tolist(),
                                  np.asarray(cmd_arm_tau,float).tolist())



    def joystick_read_callback(self):
        if not self.has_joystick_interface:
            return
        with self.controller_lock:
            disconnected = self._joystick_disconnected
            toggle = self._pending_mode_toggle
            self._pending_mode_toggle = False
            self.teleop_wrench_body_6 = [
                self.rov_surge, self.rov_sway, self.rov_z,
                self.rov_roll, self.rov_pitch, self.rov_yaw
            ]
            self.teleop_arm_effort_5 = [
                self.jointe, self.jointd, self.jointc, self.jointb, self.jointa
            ]
        if disconnected:
            self.has_joystick_interface = False
            if self.control_mode == ControlMode.TELEOP:
                self.stop_execution()
            return
        if toggle:
            self.set_control_mode(ControlMode.PLANNER if self.control_mode == ControlMode.TELEOP
                                  else ControlMode.TELEOP)
