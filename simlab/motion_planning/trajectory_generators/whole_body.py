"""Local, path-preserving whole-body timing and deterministic evaluation.

Each geometric edge uses a quintic rest-to-rest time law. Translation and
joints stay on their straight edges; rotation follows the shortest SO(3)
geodesic. Stops at vertices preserve the collision-checked path exactly.
This is conservative timing, not time or energy optimization.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from simlab.motion_planning.whole_body import WholeBodyReference, finite_array
from simlab.motion_planning.trajectory_generators.base import WholeBodyTrajectorySamplerTemplate


FRD_FROM_FLU = np.array([1., -1., -1.])


def trajectory_from_payload(payload, resource_directory=None):
    """Decode the exact admitted representation; never fit a new interpolant."""
    kind = payload.get('type') if isinstance(payload, dict) else None
    if kind == WholeBodyTrajectory.representation_type:
        return WholeBodyTrajectory.from_payload(payload)
    from simlab.motion_planning.trajectory_generators.task_curve import TaskCurveTrajectory
    if kind == TaskCurveTrajectory.representation_type:
        return TaskCurveTrajectory.from_payload(payload, resource_directory=resource_directory)
    from simlab.motion_planning.trajectory_generators.nonlinear_timing import PolynomialTaskTrajectory
    if kind == PolynomialTaskTrajectory.representation_type:
        return PolynomialTaskTrajectory.from_payload(payload, resource_directory=resource_directory)
    from simlab.motion_planning.trajectory_generators.smooth_task_curve import SmoothTaskTrajectory
    if kind == SmoothTaskTrajectory.representation_type:
        return SmoothTaskTrajectory.from_payload(payload, resource_directory=resource_directory)
    raise ValueError('Unsupported timed trajectory representation')


class WholeBodyTrajectory(WholeBodyTrajectorySamplerTemplate):
    representation_type = 'simlab.stop_quintic_se3.v1'

    def __init__(self, configurations, durations):
        values = np.asarray(configurations, dtype=float)
        if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] < 7:
            raise ValueError('Configurations require at least two XYZ/WXYZ/joint rows')
        self.configurations = finite_array(values, values.shape, 'configurations')
        if not np.allclose(np.linalg.norm(values[:, 3:7], axis=1), 1., atol=1e-8, rtol=0):
            raise ValueError('Trajectory requires unit WXYZ quaternions')
        self.durations = finite_array(durations, (len(values)-1,), 'durations')
        if np.any(self.durations <= 0):
            raise ValueError('Segment durations must be positive')
        self.times = np.r_[0., np.cumsum(self.durations)]
        self.rotations = Rotation.from_quat(values[:, [4, 5, 6, 3]])
        self.rotation_vectors = (self.rotations[:-1].inv()*self.rotations[1:]).as_rotvec()

    @property
    def duration(self):
        return float(self.times[-1])

    def sample(self, time_from_start):
        t = float(time_from_start)
        if not np.isfinite(t) or t < 0 or t > self.duration:
            raise ValueError('Sample time is outside trajectory domain')
        i = min(int(np.searchsorted(self.times, t, side='right'))-1, len(self.durations)-1)
        values = self._sample_arrays(i, np.clip((t-self.times[i])/self.durations[i], 0., 1.))
        return WholeBodyReference(*values)

    def _sample_arrays(self, index, u):
        """One evaluator for scalar control samples and batched admission."""
        u = np.asarray(u, dtype=float)
        duration = self.durations[index]
        s = u**3*(10.+u*(-15.+6.*u))
        ds = 30.*u**2*(1.-u)**2/duration
        dds = 60.*u*(1.-u)*(1.-2.*u)/duration**2
        a, b = self.configurations[index:index+2]
        delta = b-a
        phi = self.rotation_vectors[index]
        rotation = self.rotations[index]*Rotation.from_rotvec(s[..., None]*phi)
        omega = phi*ds[..., None]
        direction = rotation.inv().apply(delta[:3])
        velocity = direction*ds[..., None]
        acceleration = direction*dds[..., None]-np.cross(omega, velocity)
        quaternion = rotation.as_quat()[..., [3, 0, 1, 2]]
        return (
            np.concatenate((a[:3]+s[..., None]*delta[:3], quaternion), axis=-1),
            np.concatenate((velocity, omega), axis=-1)*np.tile(FRD_FROM_FLU, 2),
            np.concatenate((acceleration, phi*dds[..., None]), axis=-1)*np.tile(FRD_FROM_FLU, 2),
            a[7:]+s[..., None]*delta[7:], delta[7:]*ds[..., None], delta[7:]*dds[..., None])

    def sample_many(self, times_from_start):
        """Keep the caller's grid, order and knot convention; batch each segment."""
        times = np.asarray(times_from_start, dtype=float)
        if (times.ndim != 1 or not np.isfinite(times).all()
                or np.any(times < 0) or np.any(times > self.duration)):
            raise ValueError('Sample times are outside trajectory domain')
        indices = np.clip(np.searchsorted(self.times, times, side='right')-1,
                          0, len(self.durations)-1)
        references = [None]*len(times)
        for index in np.unique(indices):
            positions = np.flatnonzero(indices == index)
            u = np.clip((times[positions]-self.times[index])/self.durations[index], 0., 1.)
            values = self._sample_arrays(index, u)
            for column, position in enumerate(positions):
                references[position] = WholeBodyReference(*(value[column] for value in values))
        return references

    def as_payload(self):
        return dict(type=self.representation_type,
                    configurations=self.configurations.tolist(), durations=self.durations.tolist())

    @classmethod
    def concatenate(cls, segments):
        """Join admitted edges without changing any geometric boundary."""
        segments = list(segments)
        if not segments:
            raise ValueError('Cannot concatenate an empty whole-body path')
        for first, second in zip(segments[:-1], segments[1:]):
            left, right = first.configurations[-1], second.configurations[0]
            if (not np.array_equal(left[:3], right[:3])
                    or not np.array_equal(left[7:], right[7:])
                    or not (np.array_equal(left[3:7], right[3:7])
                            or np.array_equal(left[3:7], -right[3:7]))):
                raise ValueError('Whole-body edges do not share an exact boundary')
        rows = np.vstack([segments[0].configurations]
                         +[segment.configurations[1:] for segment in segments[1:]])
        return cls(rows, np.concatenate([segment.durations for segment in segments]))

    @classmethod
    def from_payload(cls, payload):
        if payload.get('type') != cls.representation_type:
            raise ValueError('Unsupported whole-body trajectory evaluator')
        return cls(payload['configurations'], payload['durations'])

    @classmethod
    def from_path(cls, configurations, limits):
        q = np.asarray(configurations, dtype=float)
        bounds = limits.validate(q.shape[1]-7)
        return cls.from_kinematic_limits(q, bounds.velocity_limits, bounds.acceleration_limits,
                                         bounds.jerk_limits)

    @classmethod
    def from_kinematic_limits(cls, configurations, velocity_limits, acceleration_limits,
                              jerk_limits=None):
        """Analytical conservative component bounds, including body derivatives.

        Linear body acceleration includes rotation of the velocity coordinates.
        Jerk, when requested, bounds the derivative of that body acceleration.
        """
        q = np.asarray(configurations, dtype=float)
        trial = cls(q, np.ones(len(q)-1))
        count = q.shape[1]-1
        velocity_limits = finite_array(velocity_limits, (count,), 'velocity limits')
        acceleration_limits = finite_array(acceleration_limits, (count,), 'acceleration limits')
        jerk_limits = (None if jerk_limits is None else
                       finite_array(jerk_limits, (count,), 'jerk limits'))
        if (np.any(velocity_limits <= 0) or np.any(acceleration_limits <= 0)
                or (jerk_limits is not None and np.any(jerk_limits <= 0))):
            raise ValueError('Trajectory derivative limits must be positive')
        durations = []
        for delta, phi in zip(np.diff(q, axis=0), trial.rotation_vectors):
            distance, angle = np.linalg.norm(delta[:3]), np.linalg.norm(phi)
            displacement = np.r_[[distance]*3, np.abs(phi), np.abs(delta[7:])]
            velocity = 1.875*displacement
            acceleration = (10./np.sqrt(3.))*displacement
            acceleration[:3] += distance*angle*1.875**2
            duration = max(.01, float(np.max(velocity/velocity_limits)),
                           float(np.sqrt(np.max(acceleration/acceleration_limits))))
            if jerk_limits is not None:
                jerk = 60.*displacement
                jerk[:3] += distance*(3.*angle*1.875*10./np.sqrt(3.)+angle**2*1.875**3)
                duration = max(duration, float(np.cbrt(np.max(jerk/jerk_limits))))
            durations.append(duration*(1.+1e-9))
        return cls(q, durations)
