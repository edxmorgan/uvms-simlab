from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from collections import OrderedDict
import json
import hashlib
from pathlib import Path
import os
import re
import shutil
import threading
import time
import uuid
from typing import Any, Callable, List

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.clock import Clock, ClockType
from rclpy.serialization import serialize_message
from std_msgs.msg import String
from rclpy.qos import QoSDurabilityPolicy, QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy

import rosbag2_py
from simlab.srv import RecordingSession


@dataclass(frozen=True)
class TopicSpec:
    name: str
    msg_cls: Any
    type_str: str
    qos_depth: Any = 10


def transient_local_qos(depth: int = 1) -> QoSProfile:
    return QoSProfile(
        history=QoSHistoryPolicy.KEEP_LAST,
        depth=int(depth),
        durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
        reliability=QoSReliabilityPolicy.RELIABLE,
    )


class BagRecorder(Node):
    def __init__(
        self,
        topics: List[TopicSpec],
        bag_base_dir: str = "~/ros_ws/recordings",
        storage_id: str = "mcap",
        serialization_format: str = "cdr",
    ):
        super().__init__("bag_recorder")

        self.declare_parameter("bag_base_dir", bag_base_dir)
        self.declare_parameter("storage_id", storage_id)
        self.declare_parameter("serialization_format", serialization_format)
        self.declare_parameter("autostart_recording", False)
        self.declare_parameter("robots_prefix", ["robot_1_"])

        self.bag_base_dir = str(self.get_parameter("bag_base_dir").value)
        self.storage_id = str(self.get_parameter("storage_id").value)
        self.declare_parameter('storage_preset_profile', 'zstd_fast' if self.storage_id == 'mcap' else '')
        self.storage_preset_profile = str(self.get_parameter('storage_preset_profile').value)
        self.declare_parameter('minimum_recording_free_bytes', 256 * 1024 * 1024)
        self.minimum_recording_free_bytes = int(self.get_parameter('minimum_recording_free_bytes').value)
        if self.minimum_recording_free_bytes < 0:
            raise ValueError('minimum_recording_free_bytes must be nonnegative')
        self.serialization_format = str(self.get_parameter("serialization_format").value)
        robot_prefixes = [str(prefix) for prefix in self.get_parameter("robots_prefix").value]
        self.bag_base_path = Path(self.bag_base_dir).expanduser()

        self.bag_dir = ""
        self.writer = None
        self._recording = False
        self._session_id = ''
        self._recorder_id = uuid.uuid4().hex
        self._last_error = ''
        self._recording_lock = threading.RLock()
        # Requests older than five minutes, or after 1024 later cancellations,
        # are outside the bounded cancellation guarantee.
        self._cancelled_sessions = OrderedDict()
        self._sync_batches = OrderedDict()
        self._sync_owner = ''
        self._status_publisher = self.create_publisher(
            String, '/bag_recorder_node/status', transient_local_qos())

        self._subs = []
        self._topic_names: List[str] = []
        self._topics = list(topics)
        self._topics.extend([TopicSpec(name, String, "std_msgs/msg/String",
                                      transient_local_qos(depth=100 if name == '/recording/video_sync' else 1))
                             for name in ("/robot_description", "/environment_scene/status", "/recording/video_sync")
                             if name not in {spec.name for spec in self._topics}])
        self._topics.extend(self._dynamic_obstacle_topic_specs())
        self._topics.extend(self._transform_topic_specs())
        if '/clock' not in {spec.name for spec in self._topics}:
            self._topics.extend(self._clock_topic_specs())
        self._topics.extend(self._desired_target_topic_specs(robot_prefixes))
        self._topics.extend(self._controller_trace_topic_specs(robot_prefixes))
        self._topics.extend(self._lyapunov_topic_specs(robot_prefixes))
        self._topics.extend(self._disturbance_topic_specs(robot_prefixes))
        self._topics.extend(self._evaluation_trace_topic_specs(robot_prefixes))


        self._topic_names = [spec.name for spec in self._topics]

        self.create_service(RecordingSession, '/bag_recorder_node/session', self.session_callback)
        self._heartbeat_clock = Clock(clock_type=ClockType.STEADY_TIME)
        self._heartbeat_timer = self.create_timer(1.0, self._storage_heartbeat, clock=self._heartbeat_clock)

        self.get_logger().info(
            f"Bag recorder ready for {len(self._topic_names)} topics. "
            "Use /bag_recorder_node/session with a recording session ID."
        )
        for n in self._topic_names[:10]:
            self.get_logger().info(f"  - {n}")
        if len(self._topic_names) > 10:
            self.get_logger().info(f"  ... (+{len(self._topic_names) - 10} more)")

        self._publish_status()
        if bool(self.get_parameter("autostart_recording").value):
            self.start_recording('autostart_'+uuid.uuid4().hex)

    def _ensure_subscriptions(self) -> None:
        if self._subs:
            return

        for spec in self._topics:
            if spec.name == '/recording/video_sync':
                continue  # Internal records are admitted only through the owning session RPC.
            cb = self._make_write_cb(spec.name)
            sub = self.create_subscription(spec.msg_cls, spec.name, cb, spec.qos_depth)
            self._subs.append(sub)

    def _destroy_subscriptions(self) -> None:
        for sub in self._subs:
            self.destroy_subscription(sub)
        self._subs = []

    @staticmethod
    def _clock_topic_specs() -> List[TopicSpec]:
        from rosgraph_msgs.msg import Clock as ClockMessage
        # Match rclpy TimeSource's clock subscription profile in Jazzy.
        qos = QoSProfile(depth=1, reliability=QoSReliabilityPolicy.BEST_EFFORT)
        return [TopicSpec('/clock', ClockMessage, 'rosgraph_msgs/msg/Clock', qos)]

    @staticmethod
    def _transform_topic_specs() -> List[TopicSpec]:
        from tf2_msgs.msg import TFMessage
        # Preserve both operational localization and physical camera geometry.
        return [TopicSpec(topic, TFMessage, "tf2_msgs/msg/TFMessage",
                          transient_local_qos(depth=100) if topic.endswith('tf_static') else 100)
                for topic in ('/tf', '/tf_static', '/simulation_truth/tf',
                              '/simulation_truth/tf_static')]

    @staticmethod
    def _controller_trace_topic_specs(robot_prefixes):
        return [spec for prefix in robot_prefixes for spec in (
            TopicSpec(f"/{prefix}/controller/context", String, "std_msgs/msg/String", transient_local_qos()),
            TopicSpec(f"/{prefix}/replay/session", String, "std_msgs/msg/String", 100),
            TopicSpec(f"/{prefix}/performance/kinematics", String, "std_msgs/msg/String", 10))]

    @staticmethod
    def _lyapunov_topic_specs(robot_prefixes):
        from simlab.msg import LyapunovDiagnostics
        return [spec for prefix in robot_prefixes for spec in (
            TopicSpec(f"/{prefix}/controller/lyapunov", LyapunovDiagnostics,
                      "simlab/msg/LyapunovDiagnostics", 256),
            TopicSpec(f"/{prefix}/controller/lyapunov_configuration", String,
                      "std_msgs/msg/String", transient_local_qos()))]

    @staticmethod
    def _evaluation_trace_topic_specs(robot_prefixes: List[str]) -> List[TopicSpec]:
        # Same explicit opt-in as the simulator publisher. Keep evaluation data
        # in the standard MCAP session instead of a second recorder.
        if "UVMS_EKF_EVALUATION_TRACE" not in os.environ:
            return []
        from std_msgs.msg import Float64MultiArray
        return [TopicSpec(f"/{prefix}ekf_evaluation_trace", Float64MultiArray,
                          "std_msgs/msg/Float64MultiArray", 2048)
                for prefix in robot_prefixes]

    @staticmethod
    def _dynamic_obstacle_topic_specs() -> List[TopicSpec]:
        from ros2_control_blue_reach_5.msg import DynamicObstacleArray
        from visualization_msgs.msg import MarkerArray

        qos = transient_local_qos(depth=1)
        return [
            TopicSpec(
                name="/dynamic_obstacles",
                msg_cls=DynamicObstacleArray,
                type_str="ros2_control_blue_reach_5/msg/DynamicObstacleArray",
                qos_depth=qos,
            ),
            TopicSpec(
                name="/dynamic_obstacle_markers",
                msg_cls=MarkerArray,
                type_str="visualization_msgs/msg/MarkerArray",
                qos_depth=qos,
            ),
        ]

    @staticmethod
    def _desired_target_topic_specs(robot_prefixes: List[str]) -> List[TopicSpec]:
        from simlab.msg import ControllerPerformance, ReferenceTargets

        topics: List[TopicSpec] = []
        for prefix in robot_prefixes:
            topics.append(
                TopicSpec(
                    name=f"/{prefix}/reference/targets",
                    msg_cls=ReferenceTargets,
                    type_str="simlab/msg/ReferenceTargets",
                    qos_depth=10,
                )
            )
            topics.append(
                TopicSpec(
                    name=f"/{prefix}/performance/controller",
                    msg_cls=ControllerPerformance,
                    type_str="simlab/msg/ControllerPerformance",
                    qos_depth=10,
                )
            )
        return topics

    @staticmethod
    def _disturbance_topic_specs(robot_prefixes: List[str]) -> List[TopicSpec]:
        from ros2_control_blue_reach_5.msg import DisturbanceCommand, DisturbanceState
        from simlab.msg import DisturbanceRunStatus, TaskWrenchEstimate
        from geometry_msgs.msg import WrenchStamped

        topics = []
        for prefix in robot_prefixes:
            base = f"/{prefix}/disturbance/"
            for suffix, cls, type_str in (
                ("command", DisturbanceCommand, "ros2_control_blue_reach_5/msg/DisturbanceCommand"),
                ("vehicle/state", DisturbanceState, "ros2_control_blue_reach_5/msg/DisturbanceState"),
                ("arm/state", DisturbanceState, "ros2_control_blue_reach_5/msg/DisturbanceState"),
                ("status", DisturbanceRunStatus, "simlab/msg/DisturbanceRunStatus"),
                ("task_wrench", WrenchStamped, "geometry_msgs/msg/WrenchStamped"),
                ("task_estimate", TaskWrenchEstimate, "simlab/msg/TaskWrenchEstimate"),
            ):
                topics.append(TopicSpec(name=base+suffix, msg_cls=cls, type_str=type_str, qos_depth=100))
        return topics

    def _status(self) -> dict:
        return dict(recording=self._recording, session_id=self._session_id,
                    bag_dir=self.bag_dir, recorder_id=self._recorder_id,
                    clock_type=int(self.get_clock().clock_type),
                    use_sim_time=bool(self.get_parameter('use_sim_time').value),
                    ros_time_ns=self.get_clock().now().nanoseconds,
                    wall_time_ns=time.time_ns(), monotonic_time_ns=time.monotonic_ns(),
                    error=self._last_error)

    def _publish_status(self, error: str | None = None) -> None:
        with self._recording_lock:
            if error is not None:
                self._last_error = error
            self._status_publisher.publish(String(data=json.dumps(self._status())))

    def _storage_heartbeat(self) -> None:
        """Check the actual recording filesystem, keeping finalization reserve."""
        with self._recording_lock:
            if self._recording:
                try:
                    free = shutil.disk_usage(self.bag_dir).free
                    if free < self.minimum_recording_free_bytes:
                        raise RuntimeError(f'Recording volume free space {free} bytes is below '
                                           f'the {self.minimum_recording_free_bytes}-byte finalization reserve')
                except OSError as error:
                    reason = f'Recording volume unavailable: {error}'
                except RuntimeError as error:
                    reason = str(error)
                else:
                    self._publish_status()
                    return
                stopped, detail = self._stop_recording_locked(self._session_id)
                if not stopped:
                    reason += f'; {detail}'
                self._publish_status(reason)
                self.get_logger().error(reason)
                return
            self._publish_status()

    def _cancel_session(self, session_id: str) -> None:
        now = time.monotonic()
        while self._cancelled_sessions and next(iter(self._cancelled_sessions.values())) <= now:
            self._cancelled_sessions.popitem(last=False)
        self._cancelled_sessions.pop(session_id, None)
        self._cancelled_sessions[session_id] = now+300.0
        while len(self._cancelled_sessions) > 1024:
            self._cancelled_sessions.popitem(last=False)

    def _session_cancelled(self, session_id: str) -> bool:
        return self._cancelled_sessions.get(session_id, 0) > time.monotonic()

    def start_recording(self, session_id: str, *, clock_type: int = 0,
                        use_sim_time: bool = False, session_directory: str = '') -> tuple[bool, str]:
        with self._recording_lock:
            if not re.fullmatch(r'[A-Za-z0-9_.-]{1,128}', session_id):
                return False, 'A valid nonempty session ID is required.'
            return self._start_recording_locked(session_id, clock_type, use_sim_time, session_directory)

    def _start_recording_locked(self, session_id, clock_type, use_sim_time, session_directory):
        if session_id and self._session_cancelled(session_id):
            return False, f'Session {session_id} was cancelled; use a new session ID.'
        status = self._status()
        if clock_type and (clock_type != status['clock_type'] or use_sim_time != status['use_sim_time']):
            return False, 'Recorder and requested ROS clock configuration differ.'
        if self.writer is not None and not self._recording:
            return False, 'Previous recording is awaiting finalization; its owner must retry stop.'
        if self._recording:
            if session_id != self._session_id:
                return False, 'Recorder is owned by another recording session.'
            self._publish_status()
            return True, f"already recording to {self.bag_dir}"

        if session_directory:
            directory = Path(session_directory).expanduser()
            if not directory.is_absolute():
                return False, 'The recording session directory must be absolute.'
        else:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            directory = self.bag_base_path / f'{ts}_{session_id[:8]}'
        directory.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(directory).free
        if free < self.minimum_recording_free_bytes:
            return False, f'Recording volume free space {free} bytes is below the finalization reserve.'
        self.bag_dir = str(directory / 'mcap')

        writer = rosbag2_py.SequentialWriter()
        storage_options = rosbag2_py.StorageOptions(uri=self.bag_dir, storage_id=self.storage_id,
                                                  storage_preset_profile=self.storage_preset_profile)
        converter_options = rosbag2_py.ConverterOptions(
            input_serialization_format=self.serialization_format,
            output_serialization_format=self.serialization_format,
        )
        writer.open(storage_options, converter_options)

        for topic_id, spec in enumerate(self._topics):
            writer.create_topic(
                rosbag2_py.TopicMetadata(
                    topic_id,
                    spec.name,
                    spec.type_str,
                    self.serialization_format,
                )
            )

        self.writer = writer
        try:
            self._ensure_subscriptions()
        except Exception:
            self._destroy_subscriptions()
            self.writer = None
            raise
        self._recording = True
        self._session_id = session_id
        self._sync_owner = session_id
        self._sync_batches.clear()
        self._last_error = ''
        message = f"recording {len(self._topic_names)} topics to {self.bag_dir}"
        self.get_logger().info(message)
        self._publish_status()
        return True, message

    def stop_recording(self, session_id: str) -> tuple[bool, str]:
        with self._recording_lock:
            if not re.fullmatch(r'[A-Za-z0-9_.-]{1,128}', session_id):
                return False, 'A valid nonempty session ID is required.'
            return self._stop_recording_locked(session_id)

    def _stop_recording_locked(self, session_id):
        if session_id:
            # A cancellation arrives independently of start delivery/order.
            self._cancel_session(session_id)
        if (self._recording or self.writer is not None) and session_id != self._session_id:
            return False, 'Recorder is owned by another recording session.'
        if not self._recording and self.writer is None:
            self._publish_status()
            return True, "recording is not active"

        path = self.bag_dir
        self._recording = False
        try:
            self._destroy_subscriptions()
            self.writer.close()
            metadata = Path(path) / 'metadata.yaml'
            if not metadata.is_file() or metadata.stat().st_size == 0:
                raise RuntimeError('Recording metadata is missing or empty; finalization is unconfirmed')
        except Exception as error:
            message = f'MCAP finalization failed: {error}; retry stop for session {self._session_id}.'
            # Keep the writer and ownership until finalization is acknowledged.
            self._publish_status(message)
            self.get_logger().error(message)
            return False, message
        self.writer = None
        self._session_id = ''
        self._last_error = ''
        message = f"stopped recording {path}"
        self.get_logger().info(message)
        self._publish_status()
        return True, message

    def session_callback(self, request, response):
        with self._recording_lock:
            try:
                command = request.command.strip()
                session_id = request.session_id
                if command == 'status':
                    response.success, response.message = True, 'Recorder status.'
                elif not re.fullmatch(r'[A-Za-z0-9_.-]{1,128}', session_id):
                    response.success, response.message = False, 'A valid nonempty session ID is required.'
                elif command == 'start':
                    response.success, response.message = self.start_recording(
                        session_id, clock_type=request.clock_type, use_sim_time=request.use_sim_time,
                        session_directory=request.session_directory)
                elif command == 'stop':
                    self._cancel_session(session_id)
                    if request.record_json:
                        if self._recording and session_id == self._session_id:
                            self._append_sync_records(session_id, request.record_json)
                        else:
                            batch = json.loads(request.record_json)
                            if (self._sync_owner != session_id
                                    or self._sync_batches.get(batch.get('batch_id')) != self._sync_fingerprint(batch)):
                                raise ValueError('Final synchronization batch was not stored before the recording closed.')
                    response.success, response.message = self.stop_recording(session_id)
                elif command == 'append':
                    self._append_sync_records(session_id, request.record_json)
                    response.success, response.message = True, 'Synchronization records stored.'
                else:
                    response.success, response.message = False, f'Unknown recording command: {command}'
            except Exception as error:
                response.success, response.message = False, f'Recording session failed: {error}'
                self._publish_status(response.message)
            status = self._status()
            for name in ('recording', 'session_id', 'bag_dir', 'recorder_id', 'clock_type',
                         'use_sim_time', 'ros_time_ns', 'wall_time_ns', 'monotonic_time_ns'):
                setattr(response, name, status[name])
            return response

    def _append_sync_records(self, session_id, payload, _depth=0):
        """Acknowledge data written by this owner, and deduplicate lost replies."""
        if not self._recording or session_id != self._session_id:
            raise ValueError('Synchronization records require the active session owner.')
        if len(payload) > 4_000_000:
            raise ValueError('Synchronization batch is too large.')
        record = json.loads(payload)
        batch_id = record.get('batch_id') if isinstance(record, dict) else None
        records = record.get('records') if isinstance(record, dict) else None
        if not isinstance(batch_id, str) or not 1 <= len(batch_id) <= 128 or not isinstance(records, list) or len(records) > 2048:
            raise ValueError('Invalid synchronization batch.')
        fingerprint = self._sync_fingerprint(record)
        if batch_id in self._sync_batches:
            if self._sync_batches[batch_id] != fingerprint:
                raise ValueError('Synchronization batch ID was reused with different data.')
            return
        previous = record.get('prior_batches', [])
        if not isinstance(previous, list) or len(previous) > 1 or (_depth and previous):
            raise ValueError('Invalid pending synchronization batch.')
        for batch in previous:
            self._append_sync_records(session_id, json.dumps(batch), _depth+1)
        self.writer.write('/recording/video_sync', serialize_message(String(data=payload)),
                          self.get_clock().now().nanoseconds)
        self._sync_batches[batch_id] = fingerprint
        if len(self._sync_batches) > 256:
            self._sync_batches.popitem(last=False)

    @staticmethod
    def _sync_fingerprint(batch):
        canonical = json.dumps(batch['records'], sort_keys=True, separators=(',', ':'), allow_nan=False)
        return hashlib.sha256(canonical.encode()).digest()

    def _make_write_cb(self, topic_name: str) -> Callable[[Any], None]:
        def _cb(msg: Any) -> None:
            with self._recording_lock:
                if not self._recording or self.writer is None:
                    return
                try:
                    self.writer.write(topic_name, serialize_message(msg), self.get_clock().now().nanoseconds)
                except Exception as error:
                    message = f'MCAP write failed: {error}'
                    stopped, detail = self._stop_recording_locked(self._session_id)
                    if not stopped:
                        message += f'; {detail}'
                    self._publish_status(message)
                    self.get_logger().error(message)
        return _cb

    def destroy_node(self):
        try:
            with self._recording_lock:
                self._recording = False
                try:
                    self._destroy_subscriptions()
                finally:
                    # Finalize locally even after the ROS context has stopped;
                    # shutdown must not depend on successful status publication.
                    try:
                        if self.writer is not None:
                            self.writer.close()
                    except Exception as error:
                        self._last_error = f'MCAP finalization failed during shutdown: {error}'
                        raise
                    finally:
                        self.writer = None
                        self._session_id = ''
        finally:
            super().destroy_node()


def main(args=None):
    rclpy.init(args=args)

    from control_msgs.msg import DynamicJointState
    from geometry_msgs.msg import PoseStamped
    from sensor_msgs.msg import CameraInfo, Image, Imu

    from rclpy.qos import qos_profile_sensor_data
    topics = [
        TopicSpec("/mavros/imu/data_raw", Imu, "sensor_msgs/msg/Imu", qos_profile_sensor_data),
        TopicSpec("/mavros/imu/data", Imu, "sensor_msgs/msg/Imu", qos_profile_sensor_data),
        TopicSpec(
            name="dynamic_joint_states",
            msg_cls=DynamicJointState,
            type_str="control_msgs/msg/DynamicJointState",
            qos_depth=10,
        ),
        TopicSpec(
            name="mocap_pose",
            msg_cls=PoseStamped,
            type_str="geometry_msgs/msg/PoseStamped",
            qos_depth=10,
        ),
        TopicSpec(
            name="/alpha/image_raw",
            msg_cls=Image,
            type_str="sensor_msgs/msg/Image",
            qos_depth=1,
        ),
        TopicSpec(
            name="/alpha/camera_info",
            msg_cls=CameraInfo,
            type_str="sensor_msgs/msg/CameraInfo",
            qos_depth=1,
        ),
    ]

    node = BagRecorder(topics=topics)

    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
