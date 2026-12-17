# path_markers.py
from dataclasses import dataclass
from geometry_msgs.msg import Point
from visualization_msgs.msg import Marker, MarkerArray
from builtin_interfaces.msg import Duration
from rclpy.qos import QoSProfile, HistoryPolicy, ReliabilityPolicy, DurabilityPolicy
import numpy as np
from scipy.spatial.transform import Rotation as R


from simlab.motion_planning.whole_body_model import (
    task_reference_poses as task_reference_poses, task_path_samples as task_path_samples)

__all__ = ['Colors', 'quaternion_from_direction', 'target_marker',
           'ReferenceMarkerPublisher', 'PathPlanner', 'task_reference_poses', 'task_path_samples']


@dataclass
class Colors:
    wp  : tuple = (0.1, 0.6, 0.95, 1.0)
    goal: tuple = (0.95, 0.2, 0.2, 1.0)
    target: tuple = (0.1, 0.9, 0.2, 1.0)


def quaternion_from_direction(velocity):
    """Quaternion WXYZ aligning local +X with a finite spatial direction."""
    vector = np.asarray(velocity, dtype=float).reshape(3)
    if not np.isfinite(vector).all():
        raise ValueError('Motion-reference velocity must be finite')
    norm = np.linalg.norm(vector)
    if norm < 1e-8:
        return np.array([1., 0., 0., 0.])
    rotation, _ = R.align_vectors([vector / norm], [[1., 0., 0.]])
    return rotation.as_quat()[[3, 0, 1, 2]]


def target_marker(*, stamp, frame_id, namespace, marker_id, xyz=None,
                  quat_wxyz=None, size=.08, as_arrow=False, ttl_sec=0.,
                  color=Colors.target, sample_stamp=None):
    """One marker geometry owner for static targets and live reference snapshots."""
    marker = Marker()
    marker.header.frame_id = frame_id
    marker.header.stamp = stamp if sample_stamp is None else sample_stamp
    marker.ns, marker.id = namespace, int(marker_id)
    marker.action = Marker.DELETE if xyz is None else Marker.ADD
    if xyz is None:
        return marker
    position = np.asarray(xyz, dtype=float).reshape(3)
    quaternion = (np.array([1., 0., 0., 0.]) if quat_wxyz is None
                  else np.asarray(quat_wxyz, dtype=float).reshape(4))
    if not np.isfinite(np.r_[position, quaternion, size, ttl_sec]).all() or size <= 0 or ttl_sec < 0:
        raise ValueError('Invalid reference marker geometry')
    marker.type = Marker.ARROW if as_arrow else Marker.SPHERE
    marker.pose.position.x, marker.pose.position.y, marker.pose.position.z = map(float, position)
    (marker.pose.orientation.w, marker.pose.orientation.x,
     marker.pose.orientation.y, marker.pose.orientation.z) = map(float, quaternion)
    marker.scale.x = float(size * 2.8 if as_arrow else size)  # full arrow length
    marker.scale.y = marker.scale.z = float(size * .15 if as_arrow else size)
    marker.color.r, marker.color.g, marker.color.b, marker.color.a = color
    marker.frame_locked = True
    nanoseconds = int(round(ttl_sec * 1e9))
    marker.lifetime = Duration(sec=nanoseconds // 1_000_000_000,
                               nanosec=nanoseconds % 1_000_000_000)
    return marker


class ReferenceMarkerPublisher:
    """Complete latest-only vehicle/tool snapshots, independent of durable paths.

    One per-robot topic and one DDS sample per reference prevents a slow display
    from replaying a queue of old individual markers or losing half a pair.
    A finite marker lifetime removes a lost clear or a stopped producer.
    """
    lifetime_sec = .5

    def __init__(self, node, prefix, *, namespace=None, base_id=0,
                 legacy_publisher=None, world_frame='world'):
        self.topic = f'/{prefix}/reference/markers'
        self.namespace = namespace or f'planner/{prefix}'
        self.marker_id = int(base_id) + 100
        self.world_frame = world_frame
        self.pub = node.create_publisher(MarkerArray, self.topic, QoSProfile(
            history=HistoryPolicy.KEEP_LAST, depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.VOLATILE))
        self._cleared = False
        if legacy_publisher is not None:
            stamp = node.get_clock().now().to_msg()
            for namespace in (self.namespace, self.namespace + '/tool'):
                legacy_publisher.publish(target_marker(stamp=stamp, frame_id=self.world_frame,
                    namespace=namespace, marker_id=self.marker_id))

    def publish(self, stamp, *, vehicle=None, tool=None):
        """Publish both slots; omitted slots explicitly delete their old marker.

        Samples contain frame_id, xyz and velocity, optional size/sample_stamp.
        The marker origin is the reference position; no latency extrapolation.
        """
        empty = vehicle is None and tool is None
        if empty and self._cleared:
            return
        sample_stamps = [sample.get('sample_stamp') or stamp
                         for sample in (vehicle, tool) if sample is not None]
        canonical_stamp = sample_stamps[0] if sample_stamps else stamp
        if any(value != canonical_stamp for value in sample_stamps):
            raise ValueError('Reference snapshot must use one sample timestamp')
        markers = []
        for suffix, sample in (('', vehicle), ('/tool', tool)):
            namespace = self.namespace + suffix
            if sample is None:
                marker = target_marker(stamp=canonical_stamp, frame_id=self.world_frame,
                    namespace=namespace, marker_id=self.marker_id)
            else:
                velocity = np.asarray(sample['velocity'], dtype=float).reshape(3)
                quaternion = quaternion_from_direction(velocity)
                marker = target_marker(stamp=canonical_stamp, frame_id=sample['frame_id'],
                    namespace=namespace, marker_id=self.marker_id, xyz=sample['xyz'],
                    quat_wxyz=quaternion, as_arrow=np.linalg.norm(velocity) > 1e-8,
                    size=sample.get('size', .08), ttl_sec=self.lifetime_sec,
                    sample_stamp=canonical_stamp)
            markers.append(marker)
        self.pub.publish(MarkerArray(markers=markers))
        self._cleared = empty

    def clear(self, stamp):
        self.publish(stamp)

class PathPlanner:
    """
    Durable waypoint, task-path and goal marker publisher.
    """

    def __init__(self, pub, ns="planner", base_id=9001, *, owns_tool_layer=True):
        self.planned_result = None
        self.ns = ns
        self.base_id = int(base_id)
        self.colors = Colors()
        self._last_arr = None
        self._last_wp_count = 0
        self._last_path_t_ns = 0
        self._last_as_line = None
        self._last_points = None
        self._last_step = None
        self._path_visible = None
        self._path_refresh_period_ns = int(0.5 * 1e9)

        self.pub = pub
        self.task_plan = None
        self.tool_layer = None
        self._owns_tool_layer = bool(owns_tool_layer)
        self._tool_namespace_cleared = False

    def clear_path(self, stamp, frame_id):
        if self._path_visible is not False:
            for marker_id in (self.base_id, self.base_id+1):
                m = Marker()
                m.header.frame_id = frame_id
                m.header.stamp = stamp
                m.ns, m.id, m.action = self.ns, marker_id, Marker.DELETE
                self.pub.publish(m)
        self._path_visible = False
        self._last_arr = None
        self._last_wp_count = 0
        self._last_path_t_ns = 0
        self._last_as_line = None
        self._last_points = None
        self._last_step = None
        self.task_plan = None
        if self.tool_layer is not None:
            self.tool_layer.clear_path(stamp, frame_id)
            self._tool_namespace_cleared = True
        elif self._owns_tool_layer and not self._tool_namespace_cleared:
            # RViz may outlive this node. Clear only the reserved tool markers
            # we own, even before a new task plan creates their display layer.
            for marker_id in (self.base_id, self.base_id+1):
                marker = Marker()
                marker.header.frame_id = frame_id
                marker.header.stamp = stamp
                marker.ns = self.ns+'/tool'
                marker.id, marker.action = marker_id, Marker.DELETE
                self.pub.publish(marker)
            self._tool_namespace_cleared = True

    def set_task_plan(self, vehicle_xyz, tool_xyz, *, timed):
        """Store display-only samples of an accepted plan; never feed execution."""
        vehicle, tool = np.asarray(vehicle_xyz, float), np.asarray(tool_xyz, float)
        if (vehicle.ndim != 2 or vehicle.shape[1:] != (3,) or len(vehicle) == 0
                or tool.shape != vehicle.shape or not np.isfinite(np.r_[vehicle,tool]).all()):
            raise ValueError('Task plan visualization requires finite matching Nx3 samples')
        self.task_plan = dict(vehicle=vehicle.copy(), tool=tool.copy(), timed=bool(timed))
        if self.tool_layer is None:
            self.tool_layer = PathPlanner(self.pub, ns=self.ns+'/tool', base_id=self.base_id,
                                          owns_tool_layer=False)
            self.tool_layer.colors = Colors(wp=(1.,.6,.05,1.), goal=(1.,.6,.05,1.))

    def update_task_plan_viz(self, stamp, frame_id):
        if self.task_plan is None:
            self.clear_path(stamp, frame_id)
            return
        for layer, points in ((self,self.task_plan['vehicle']), (self.tool_layer,self.task_plan['tool'])):
            layer.update_path_viz(stamp, frame_id, points, step=1, wp_size=.015,
                                  goal_size=.065, as_line=self.task_plan['timed'])

    def update_path_viz(self,
               stamp,
               frame_id,
               xyz_np,
               step=3,
               wp_size=0.08,
               goal_size=0.14,
               as_line=False):
        """
        xyz_np is Nx3, in frame_id coordinates. If None or empty, markers are cleared.
        """

        if xyz_np is None or len(xyz_np) == 0:
            self.clear_path(stamp, frame_id)
            return

        t_ns = int(stamp.sec * 1_000_000_000 + stamp.nanosec)
        arr = np.asarray(xyz_np, dtype=float)
        step = max(1, int(step))
        changed = (
            self._last_arr is None
            or self._last_as_line != as_line
            or self._last_step != step
            or self._last_arr.shape != arr.shape
            or np.max(np.abs(self._last_arr - arr)) > 1e-4
        )
        refresh_due = (t_ns - self._last_path_t_ns) >= self._path_refresh_period_ns
        if not changed and not refresh_due:
            return

        if changed:
            self._last_arr = arr.copy()
        self._last_path_t_ns = t_ns
        self._last_as_line = as_line
        self._last_step = step

        # Display density must not depend on the planner's waypoint count.
        # Sample each original edge independently so corners are never cut.
        # These points are visualization only, not inputs to the generator.
        if changed:
            lengths = np.linalg.norm(np.diff(arr, axis=0), axis=1)
            spacing = max(0.2 * step, float(lengths.sum()) / 10000.)
            pts_vis = list(arr) if as_line else []
            if not as_line:
                for start, end, length in zip(arr[:-1], arr[1:], lengths):
                    count = max(1, int(np.ceil(length / spacing)))
                    pts_vis.extend(start + (end-start) * t for t in np.arange(count) / count)
            self._last_points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in pts_vis]

        # waypoint list
        wp = Marker()
        wp.header.frame_id = frame_id
        wp.header.stamp = stamp
        wp.ns = self.ns
        wp.id = self.base_id
        wp.type = Marker.LINE_STRIP if as_line else Marker.SPHERE_LIST
        wp.action = Marker.ADD
        wp.scale.x = float(wp_size)
        wp.scale.y = float(wp_size)
        wp.scale.z = float(wp_size)
        wp.pose.orientation.w = 1.0
        wp.color.r, wp.color.g, wp.color.b, wp.color.a = self.colors.wp
        wp.frame_locked = True
        wp.points = self._last_points

        # clear old list if subsampling collapsed to zero
        wp_count = len(wp.points)
        if self._last_wp_count > 0 and wp_count == 0:
            clear = Marker()
            clear.header.frame_id = frame_id
            clear.header.stamp = stamp
            clear.ns = self.ns
            clear.id = self.base_id
            clear.action = Marker.DELETE
            self.pub.publish(clear)
        self._last_wp_count = wp_count

        # goal sphere from the true last element
        gx, gy, gz = map(float, arr[-1])
        goal = Marker()
        goal.header.frame_id = frame_id
        goal.header.stamp = stamp
        goal.ns = self.ns
        goal.id = self.base_id + 1
        goal.type = Marker.SPHERE
        goal.action = Marker.ADD
        goal.scale.x = float(goal_size)
        goal.scale.y = float(goal_size)
        goal.scale.z = float(goal_size)
        goal.pose.position.x = gx
        goal.pose.position.y = gy
        goal.pose.position.z = gz
        goal.pose.orientation.w = 1.0
        goal.color.r, goal.color.g, goal.color.b, goal.color.a = self.colors.goal
        goal.frame_locked = True

        if wp_count > 0:
            self.pub.publish(wp)
        self.pub.publish(goal)
        self._path_visible = True
