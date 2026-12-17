from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation
from rclpy.node import Node
from ruckig import InputParameter, Result, Ruckig, Synchronization, Trajectory
from bisect import bisect_right

from simlab.motion_planning.trajectory_generators.base import VehicleTrajectoryGeneratorTemplate


def encode_trajectory(trajectory):
    """Transfer Ruckig's exact constant-jerk coefficients, without resampling."""
    profiles = []
    for section in trajectory.profiles:
        encoded = []
        for profile in section:
            item = {name: list(getattr(profile, name)) for name in ('t', 'p', 'v', 'a', 'j')}
            item['ends'] = np.cumsum(item['t']).tolist()
            item['brake'] = {name: list(getattr(profile.brake, name))
                             for name in ('t', 'p', 'v', 'a', 'j')}
            item['brake']['duration'] = profile.brake.duration
            encoded.append(item)
        profiles.append(encoded)
    return dict(duration=trajectory.duration, ends=list(trajectory.intermediate_durations), profiles=profiles)


def _phase_state(position, velocity, acceleration, jerk, t):
    return (position + t*(velocity + t*(acceleration/2. + t*jerk/6.)),
            velocity + t*(acceleration + t*jerk/2.), acceleration + t*jerk)


def sample_trajectory(data, elapsed):
    """Evaluate the exported profiles using Ruckig's at_time convention."""
    section = bisect_right(data['ends'], elapsed)
    finished = elapsed >= data['duration']
    if finished:
        section = len(data['profiles']) - 1
    local = elapsed - (data['ends'][section - 1] if section else 0.)
    result = []
    for profile in data['profiles'][section]:
        t = local
        brake = profile['brake']
        if section == 0:
            t -= brake['duration']
        if not finished and section == 0 and t < 0.:
            t = local
            index = int(t >= brake['t'][0])
            if index:
                t -= brake['t'][0]
            source = brake
            jerk = source['j'][index]
        elif finished or t >= profile['ends'][-1]:
            t -= profile['ends'][-1]
            source, index, jerk = profile, -1, 0.
        else:
            index = bisect_right(profile['ends'], t)
            if index:
                t -= profile['ends'][index - 1]
            source, jerk = profile, profile['j'][index]
        position, velocity, acceleration = (source[name][index] for name in ('p', 'v', 'a'))
        result.append(_phase_state(position,velocity,acceleration,jerk,t))
    return tuple(map(list, zip(*result)))


def reduce_position_path(points):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError('trajectory path must contain finite XYZ positions')
    vertices = [points[0]]
    for point in points[1:]:
        if np.linalg.norm(point-vertices[-1]) <= 1e-12:
            continue
        while len(vertices) > 1:
            incoming, outgoing = vertices[-1]-vertices[-2], point-vertices[-1]
            if (np.dot(incoming, outgoing) <= 0. or
                    np.linalg.norm(np.cross(incoming, outgoing)) >
                    1e-10*np.linalg.norm(incoming)*np.linalg.norm(outgoing)):
                break
            vertices.pop()
        vertices.append(point)
    if len(vertices) == 1:
        vertices.append(points[-1])
    return np.array(vertices)


def calculate_trajectory(settings):
    """Calculate locally; Community Ruckig's waypoint API requires its cloud.

    Remove only redundant collinear samples. Reach every remaining corner
    with zero velocity/acceleration before starting the next straight segment.
    Phase synchronization keeps rest-to-rest XYZ segments on the planned line;
    an initial measured velocity is retained for the first segment.
    """
    points = np.asarray([settings['current_position'],
                         *settings['intermediate_positions'], settings['target_position']], dtype=float)
    vertices = reduce_position_path(points)

    inp = InputParameter(3)
    for name, value in settings.items():
        if name != 'intermediate_positions':
            setattr(inp, name, value)
    inp.synchronization = Synchronization.Phase
    otg = Ruckig(3, .01)
    combined = dict(duration=0., ends=[], profiles=[])
    for index, target in enumerate(vertices[1:], start=1):
        final = index == len(vertices)-1
        inp.target_position = target.tolist()
        inp.target_velocity = settings['target_velocity'] if final else [0.]*3
        inp.target_acceleration = settings['target_acceleration'] if final else [0.]*3
        trajectory = Trajectory(3)
        result = otg.calculate(inp, trajectory)
        if result not in (Result.Working, Result.Finished):
            raise RuntimeError(f'Ruckig calculation failed: {result}')
        segment = encode_trajectory(trajectory)
        combined['ends'].extend(combined['duration']+end for end in segment['ends'])
        combined['profiles'].extend(segment['profiles'])
        combined['duration'] += segment['duration']
        inp.current_position = inp.target_position
        inp.current_velocity = inp.target_velocity
        inp.current_acceleration = inp.target_acceleration
    return combined


def trajectory_speed_bound(data):
    """Bound Euclidean speed using extrema of each constant-jerk phase."""
    maxima = np.zeros(3)
    for section in data['profiles']:
        for axis, profile in enumerate(section):
            for phase in (profile, profile['brake']):
                for duration, velocity, acceleration, jerk in zip(
                        phase['t'], phase['v'], phase['a'], phase['j']):
                    times = [0., duration]
                    if jerk and 0. < -acceleration / jerk < duration:
                        times.append(-acceleration / jerk)
                    maxima[axis] = max(maxima[axis], *(abs(velocity + acceleration*t + .5*jerk*t*t)
                                                       for t in times))
    if not np.isfinite(maxima).all():
        raise ValueError('trajectory speed bound is nonfinite')
    return float(np.linalg.norm(maxima))


def trajectory_position_bounds(data):
    """Exact axis extrema of native cubic position phases, including braking."""
    limits = np.array([[float('inf'),float('-inf')]]*3)
    for section in data['profiles']:
        for axis,profile in enumerate(section):
            values = [profile['p'][-1]]
            for phase in (profile,profile['brake']):
                for duration,p,v,a,j in zip(phase['t'],phase['p'],phase['v'],phase['a'],phase['j']):
                    if duration <= 0:
                        continue
                    times = [0.,duration]
                    roots = np.roots([.5*j,a,v]) if j or a else []
                    times.extend(float(r.real) for r in roots
                                 if abs(r.imag)<1e-10 and 0<r.real<duration)
                    values.extend(_phase_state(p,v,a,j,t)[0] for t in times)
            limits[axis,0] = min(limits[axis,0],min(values))
            limits[axis,1] = max(limits[axis,1],max(values))
    return limits


class RuckigVehicleTrajectoryGenerator(VehicleTrajectoryGeneratorTemplate):
    registry_name = "ruckig"

    def __init__(self, rclpy_node: Node, dofs: int, control_dt: float, max_waypoints: int):
        if dofs != 3:
            raise ValueError("RuckigVehicleTrajectoryGenerator is intended for 3 DoF position (x, y, z)")
        self.max_waypoints = max_waypoints
        self.control_dt = float(control_dt)  # Construction metadata; execution time is supplied by its owner.
        self.prepared = None
        self.reference_sampler = None
        self.execution_start = None
        self.elapsed = 0.
        self.rclpy_node = rclpy_node
        self.inp = InputParameter(dofs)
        self.active = False
        self.last_result = None

    def start_from_path(
        self,
        current_position,
        path_xyz,
        max_vel,
        max_acc,
        max_jerk,
        current_velocity=None,
    ):
        path_xyz = np.asarray(path_xyz, dtype=float)
        if path_xyz.ndim != 2 or path_xyz.shape[1] != 3:
            raise ValueError("path_xyz must be an array of shape (N, 3)")

        current_position = np.asarray(current_position, dtype=float)
        if current_position.shape != (3,):
            raise ValueError("current_position must be length 3")

        max_vel = np.asarray(max_vel, dtype=float)
        max_acc = np.asarray(max_acc, dtype=float)
        max_jerk = np.asarray(max_jerk, dtype=float)

        if current_velocity is None:
            current_velocity = np.zeros(3, dtype=float)
        else:
            current_velocity = np.asarray(current_velocity, dtype=float)
            if current_velocity.shape != (3,) or not np.all(np.isfinite(current_velocity)):
                raise ValueError("current_velocity must be length 3 with finite values")

        self.prepared = None
        self.reference_sampler = None
        self.execution_start = None
        self.elapsed = 0.
        self.inp.current_position = current_position.tolist()
        self.inp.current_velocity = current_velocity.tolist()
        self.inp.current_acceleration = [0.0, 0.0, 0.0]

        if path_xyz.shape[0] > 2:
            intermediate = [row.tolist() for row in path_xyz[1:-1]]
        else:
            intermediate = []

        self.inp.intermediate_positions = intermediate
        self.inp.target_position = path_xyz[-1].tolist()
        self.inp.target_velocity = [0.0, 0.0, 0.0]
        self.inp.target_acceleration = [0.0, 0.0, 0.0]

        self.inp.max_velocity = max_vel.tolist()
        self.inp.max_acceleration = max_acc.tolist()
        self.inp.max_jerk = max_jerk.tolist()
        self.active = True
        self.last_result = None
        speed = float(np.linalg.norm(current_velocity))
        if speed > 1e-4:
            self.rclpy_node.get_logger().info(
                f"Ruckig trajectory seeded with current velocity {current_velocity.round(3).tolist()} m/s"
            )


    def calculation_request(self):
        return {name: list(getattr(self.inp, name)) for name in (
            'current_position', 'current_velocity', 'current_acceleration',
            'target_position', 'target_velocity', 'target_acceleration',
            'intermediate_positions', 'max_velocity', 'max_acceleration', 'max_jerk')}

    def install_calculation(self, prepared):
        self.prepared = prepared
        self.reference_sampler = None
        self.execution_start = None
        self.elapsed = 0.
        self.active = True

    def install_pose_calculation(self, prepared):
        from simlab.motion_planning.trajectory_generators.vehicle_reference import VehicleReferenceTrajectory
        self.reference_sampler = VehicleReferenceTrajectory(prepared)
        self.execution_start = None
        self.elapsed = 0.
        self.active = True
        self.last_result = None

    def reference_at(self, elapsed):
        """Read the planner-owned pose evaluator at the execution owner's time."""
        if self.reference_sampler is None:
            raise ValueError('Vehicle pose reference has not been compiled')
        self.elapsed = min(max(0.,float(elapsed)),self.reference_sampler.duration)
        reference = self.reference_sampler.sample(self.elapsed)
        self.last_result = (Result.Finished if self.elapsed == self.reference_sampler.duration
                            else Result.Working)
        self.active = self.last_result != Result.Finished
        return reference

    def speed_bound(self):
        if self.reference_sampler is not None:
            return self.reference_sampler.speed_bound()
        if self.prepared is None:
            raise ValueError('speed bound requires a calculated trajectory')
        return trajectory_speed_bound(self.prepared)

    def position_bounds(self):
        if self.reference_sampler is not None:
            return self.reference_sampler.position_bounds()
        if self.prepared is None:
            raise ValueError('position bounds require a calculated trajectory')
        return trajectory_position_bounds(self.prepared)

    def current_reference(self):
        if not self.active:
            return None
        if self.reference_sampler is not None:
            sample = self.reference_sampler.sample(self.elapsed)
            rotation = Rotation.from_quat(sample.vehicle_pose[[4,5,6,3]])
            return (sample.vehicle_pose[:3].copy(),
                    rotation.apply(sample.body_velocity[:3]*[1.,-1.,-1.]),
                    rotation.apply(sample.body_acceleration[:3]*[1.,-1.,-1.]))
        if self.prepared is not None:
            return tuple(np.asarray(v) for v in sample_trajectory(self.prepared, self.elapsed))
        return tuple(np.array(getattr(self.inp, 'current_' + field), dtype=float)
                     for field in ('position', 'velocity', 'acceleration'))

    def preview_position(self, t_offset):
        """Evaluate a future reference position without advancing execution."""
        if not np.isfinite(t_offset) or t_offset < 0:
            raise ValueError('preview offset must be finite and nonnegative')
        if self.reference_sampler is not None:
            return self.reference_sampler.sample(min(self.reference_sampler.duration,
                self.elapsed+t_offset)).vehicle_pose[:3].copy()
        if self.prepared is not None:
            elapsed = min(self.prepared['duration'], self.elapsed + t_offset)
            return np.asarray(sample_trajectory(self.prepared, elapsed)[0])
        raise ValueError('preview requires a calculated trajectory')

    def preview_samples(self, *, horizon=None, sample_dt=0.05):
        """Read the active Ruckig output; never calculate or advance execution."""
        if not self.active:
            return []
        if not np.isfinite(sample_dt) or sample_dt <= 0:
            raise ValueError('sample period must be positive and finite')
        if self.reference_sampler is not None:
            remaining = max(0.,self.reference_sampler.duration-self.elapsed)
            duration = remaining if horizon is None else min(remaining,max(0.,float(horizon)))
            count = 1 if duration == 0 else int(np.ceil(duration/sample_dt))+1
            if count > 20000:
                raise ValueError('trajectory exceeds preview sample budget')
            vertices = self.reference_sampler.times-self.elapsed
            offsets = np.unique(np.r_[np.linspace(0.,duration,count),
                vertices[(vertices>=0)&(vertices<=duration)]])
            return [(float(t),self.preview_position(float(t))) for t in offsets]
        if self.prepared is not None:
            remaining = max(0., self.prepared['duration'] - self.elapsed)
            duration = remaining if horizon is None else min(remaining, max(0., float(horizon)))
            count = 1 if duration == 0 else int(np.ceil(duration / sample_dt)) + 1
            if count > 20000:
                raise ValueError('trajectory exceeds preview sample budget')
            return [(float(t), self.preview_position(float(t))) for t in np.linspace(0., duration, count)]
        return []  # Calculation has not been installed yet.

    def close(self):
        self.active = False
        self.inp = None
        self.prepared = None
        self.reference_sampler = None
        self.execution_start = None
        self.rclpy_node = None
