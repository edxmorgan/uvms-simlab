"""Compile vehicle-only paths with shared heading and exact native timing.

Translation retains the local Ruckig coefficients. Explicit turns use the same
SO(3) quintic evaluator as whole-body motion. Execution reads this immutable
compiled timeline; heading never changes in the executor.
"""
import numpy as np
import copy
from types import MappingProxyType
from types import SimpleNamespace
from scipy.spatial.transform import Rotation
from simlab.motion_planning.heading import (
    compile_heading_path, horizontal_bearing, validate_horizontal_resolution)
from simlab.motion_planning.motion_cost import trajectory_cost
from simlab.motion_planning.whole_body import (
    WholeBodyReference, DEFAULT_MOTION_WEIGHTS, DEFAULT_HEADING_PREFERENCE_WEIGHT)
from simlab.motion_planning.trajectory_generators.whole_body import WholeBodyTrajectory
from simlab.motion_planning.trajectory_generators.ruckig import (
    calculate_trajectory, sample_trajectory, trajectory_speed_bound,
    trajectory_position_bounds, reduce_position_path)


def calculate_vehicle_reference(settings, configurations, heading_mode, angular_limits,
                                horizontal_resolution_m, *, motion_weights=DEFAULT_MOTION_WEIGHTS,
                                heading_preference_weight=DEFAULT_HEADING_PREFERENCE_WEIGHT, check_budget=None):
    """Compile timed travel and turns for the selected vehicle heading mode."""
    resolution = validate_horizontal_resolution(horizontal_resolution_m)
    original = np.asarray(configurations,float)
    positions = reduce_position_path(original[:,:3])
    vertices = np.column_stack((positions,np.tile(original[0,3:7],(len(positions),1))))
    vertices[-1,3:7] = original[-1,3:7]
    if heading_mode == 'path_heading':
        # Retain the incoming bearing at corners until the next in-place turn.
        for i in range(1, len(vertices) - 1):
            yaw = horizontal_bearing(positions[i, :2] - positions[i - 1, :2],
                                     horizontal_resolution_m=resolution)
            vertices[i, 3:7] = (vertices[i - 1, 3:7] if yaw is None else
                                Rotation.from_euler('z', yaw).as_quat()[[3, 0, 1, 2]])
    elif heading_mode == 'goal':
        vertices[1:-1, 3:7] = vertices[-1, 3:7]
    elif heading_mode == 'free':
        distances = np.r_[0., np.cumsum(np.linalg.norm(np.diff(positions, axis=0), axis=1))]
        progress = (distances / distances[-1] if distances[-1] > 0
                    else np.linspace(0., 1., len(vertices)))
        r0, r1 = Rotation.from_quat(vertices[[0, -1]][:, [4, 5, 6, 3]])
        phi = (r0.inv() * r1).as_rotvec()
        vertices[1:-1, 3:7] = (r0 * Rotation.from_rotvec(progress[1:-1, None] * phi)).as_quat()[:, [3, 0, 1, 2]]

    if check_budget is not None:
        check_budget()
    path = compile_heading_path(vertices, heading_mode, horizontal_resolution_m=resolution)
    rest_settings = dict(settings, current_velocity=[0.] * 3, current_acceleration=[0.] * 3)
    result = _compile_vehicle_reference(rest_settings, path, heading_mode, angular_limits, resolution)
    velocity=np.asarray(settings['current_velocity'],float)
    acceleration=np.asarray(settings.get('current_acceleration',[0.]*3),float)
    if np.linalg.norm(np.r_[velocity,acceleration])>1e-8:
        # All candidates have the same measured-start braking prefix. Compile
        # it once after selection and install it once in the issued timeline.
        brake=_compile_vehicle_reference(settings,vertices[[0,0]],heading_mode,angular_limits,resolution)
        result['phases']=brake['phases']+result['phases']
    result['heading_connection_kind'] = heading_mode
    bounds = SimpleNamespace(velocity_limits=np.r_[settings['max_velocity'], angular_limits['velocity']])
    result['heading_cost'] = trajectory_cost(
        VehicleReferenceTrajectory(result), bounds, motion_weights, heading_mode=heading_mode,
        heading_preference_weight=heading_preference_weight).as_payload()
    return result


def _compile_vehicle_reference(settings,path,heading_mode,angular_limits,resolution):
    path=np.asarray(path,float)
    phases = []
    velocity = np.asarray(settings['current_velocity'], float)

    def translation(a, b, initial_velocity, initial_acceleration=None):
        config = dict(settings)
        config.update(current_position=a[:3].tolist(), target_position=b[:3].tolist(),
            intermediate_positions=[], current_velocity=np.asarray(initial_velocity).tolist(),
            current_acceleration=([0.]*3 if initial_acceleration is None else
                                  np.asarray(initial_acceleration).tolist()),
            target_velocity=[0.]*3, target_acceleration=[0.]*3)
        data = calculate_trajectory(config)
        phases.append(dict(kind='translation', duration=data['duration'], pose=a.tolist(), profile=data))

    # Measured moving starts get a native, explicitly represented braking curve.
    # Its excursion is included in the same timed preview used for admission.
    acceleration = np.asarray(settings.get('current_acceleration',[0.]*3),float)
    if np.linalg.norm(np.r_[velocity,acceleration]) > 1e-8:
        translation(path[0], path[0], velocity, acceleration)
    v = np.r_[settings['max_velocity'], angular_limits['velocity']]
    acc = np.r_[settings['max_acceleration'], angular_limits['acceleration']]
    jerk = np.r_[settings['max_jerk'], angular_limits['jerk']]
    for a, b in zip(path[:-1], path[1:]):
        distance = np.linalg.norm(b[:3]-a[:3])
        angle = (Rotation.from_quat(a[[4,5,6,3]]).inv()
                 * Rotation.from_quat(b[[4,5,6,3]])).magnitude()
        if distance <= 1e-12 and angle <= 1e-12:
            continue
        if distance > 1e-12 and angle < 1e-10:
            translation(a, b, np.zeros(3))
        else:
            turn = WholeBodyTrajectory.from_kinematic_limits([a,b], v, acc, jerk)
            phases.append(dict(kind='pose', duration=turn.duration, trajectory=turn.as_payload()))
    if not phases:
        rest = WholeBodyTrajectory(path[[0,-1]], [.01])
        phases.append(dict(kind='pose', duration=rest.duration, trajectory=rest.as_payload()))
    return dict(type='simlab.vehicle_reference.v1', phases=phases,
                configurations=path.tolist(), heading_mode=heading_mode,
                heading_horizontal_resolution_m=resolution)


class VehicleReferenceTrajectory:
    """Pure continuous evaluator shared by execution, previews and validation."""
    def __init__(self, payload):
        if payload.get('type') != 'simlab.vehicle_reference.v1':
            raise ValueError('Invalid compiled vehicle reference')
        def freeze(value):
            if isinstance(value,dict):
                return MappingProxyType({key:freeze(item) for key,item in value.items()})
            if isinstance(value,(list,tuple)):
                return tuple(freeze(item) for item in value)
            return value
        self.phases = freeze(copy.deepcopy(payload['phases']))
        if not self.phases:
            raise ValueError('Vehicle reference has no phases')
        durations = np.array([p['duration'] for p in self.phases], float)
        if not np.isfinite(durations).all() or np.any(durations <= 0):
            raise ValueError('Invalid vehicle reference phase duration')
        times = np.r_[0.,np.cumsum(durations)]
        self.times = np.frombuffer(times.tobytes(),dtype=times.dtype)
        configurations = np.array(payload['configurations'], float, copy=True)
        self.configurations = np.frombuffer(configurations.tobytes(),dtype=configurations.dtype).reshape(configurations.shape)
        self.heading_mode = payload['heading_mode']
        resolution = payload.get('heading_horizontal_resolution_m')
        self.heading_horizontal_resolution_m = (None if resolution is None else
            validate_horizontal_resolution(resolution))
        self._pose_samplers = tuple(WholeBodyTrajectory.from_payload(p['trajectory'])
                                   if p['kind']=='pose' else None for p in self.phases)

    @property
    def duration(self):
        return float(self.times[-1])

    def sample(self, elapsed):
        t = float(elapsed)
        if not np.isfinite(t) or not 0 <= t <= self.duration:
            raise ValueError('Vehicle sample outside trajectory domain')
        i = min(int(np.searchsorted(self.times,t,side='right'))-1,len(self.phases)-1)
        p = self.phases[i]
        local = min(p['duration'],max(0.,t-self.times[i]))
        if self._pose_samplers[i] is not None:
            return self._pose_samplers[i].sample(local)
        xyz, velocity, acceleration = map(np.asarray, sample_trajectory(p['profile'],local))
        rotation = Rotation.from_quat(np.asarray(p['pose'])[[4,5,6,3]])
        flip = np.array([1.,-1.,-1.])
        return WholeBodyReference(np.r_[xyz,p['pose'][3:7]],
            np.r_[rotation.inv().apply(velocity)*flip,np.zeros(3)],
            np.r_[rotation.inv().apply(acceleration)*flip,np.zeros(3)], [],[],[])

    def speed_bound(self):
        bounds = []
        for p in self.phases:
            if p['kind']=='translation':
                bounds.append(trajectory_speed_bound(p['profile']))
            else:
                q=np.asarray(p['trajectory']['configurations']);dur=np.asarray(p['trajectory']['durations'])
                bounds.append(float(np.max(1.875*np.linalg.norm(np.diff(q[:,:3],axis=0),axis=1)/dur)))
        return max(bounds)

    def position_bounds(self):
        bounds = []
        for p in self.phases:
            if p['kind']=='translation':
                bounds.append(trajectory_position_bounds(p['profile']))
            else:
                xyz=np.asarray(p['trajectory']['configurations'])[:,:3]
                bounds.append(np.column_stack((xyz.min(axis=0),xyz.max(axis=0))))
        values=np.asarray(bounds)
        return np.column_stack((values[:,:,0].min(axis=0),values[:,:,1].max(axis=0)))
