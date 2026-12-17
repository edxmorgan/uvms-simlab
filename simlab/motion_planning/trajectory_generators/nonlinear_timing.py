"""Source-path timing candidates with a transported polynomial progress law.

The optimizer proposes candidates. The caller owns independent final admission.
"""
from math import comb

import numpy as np
from scipy.optimize import minimize
from simlab.motion_planning.trajectory_generators.polynomial_bounds import derivative_control_bounds
from simlab.motion_planning.trajectory_generators.task_curve import _padded

from simlab.motion_planning.trajectory_generators.task_curve import TaskCurveTrajectory


def bernstein(control, u):
    control = np.asarray(control)
    u = np.asarray(u)
    degree = len(control)-1
    return sum(value*comb(degree, i)*u**i*(1-u)**(degree-i)
               for i, value in enumerate(control))


class PolynomialTaskTrajectory(TaskCurveTrajectory):
    """Piecewise source geometry with independent monotone degree-seven timing."""
    representation_type = 'simlab.polynomial_task_curve.v1'

    def __init__(self, task_nodes, durations, assets, *, progress_controls,
                 position_constraint=None, orientation_modes=None):
        super().__init__(task_nodes, durations, assets,
                         position_constraint=position_constraint, orientation_modes=orientation_modes)
        controls = np.asarray(progress_controls, float)
        if (controls.shape != (len(self.durations), 8) or not np.isfinite(controls).all()
                or np.any(np.diff(controls, axis=1) < 0)
                or np.any(controls[:, :3] != 0) or np.any(controls[:, -3:] != 1)):
            raise ValueError('Timing requires monotone rest-to-rest Bernstein controls')
        self.progress_controls = controls.copy()
        self.progress_controls.setflags(write=False)

    @classmethod
    def from_geometry(cls, path, durations, progress_controls):
        result = cls(path.task_nodes, durations, path.assets, progress_controls=progress_controls,
                     position_constraint=path.position_constraint, orientation_modes=path.orientation_modes)
        result._geometry = path
        result.configurations = path.configurations
        result._coarse = path._coarse
        result.source_signature = path.source_signature
        return result

    def _evaluate(self, index, progress):
        geometry = getattr(self, '_geometry', None)
        return (geometry._evaluate(index, progress) if geometry is not None
                else super()._evaluate(index, progress))

    def _reference_outputs(self, index, progress):
        geometry = getattr(self, '_geometry', None)
        return (geometry._reference_outputs(index, progress) if geometry is not None
                else super()._reference_outputs(index, progress))

    def path_tangent_at(self, index, progress):
        geometry = getattr(self, '_geometry', None)
        return (geometry.path_tangent_at(index, progress) if geometry is not None
                else super().path_tangent_at(index, progress))

    def vehicle_rotation_is_geodesic(self, index):
        geometry = getattr(self, '_geometry', None)
        return (geometry.vehicle_rotation_is_geodesic(index) if geometry is not None
                else super().vehicle_rotation_is_geodesic(index))

    def constant_arm_position_bounds(self, index):
        geometry = getattr(self, '_geometry', None)
        return (geometry.constant_arm_position_bounds(index) if geometry is not None
                else super().constant_arm_position_bounds(index))

    def arm_position_bounds(self, index):
        geometry = getattr(self, '_geometry', None)
        if geometry is not None and hasattr(geometry, 'arm_position_bounds'):
            return geometry.arm_position_bounds(index)
        joints = self.task_nodes[index:index+2, 7:]
        return np.column_stack((joints.min(axis=0), joints.max(axis=0)))

    def _sample_arrays(self, index, u):
        controls = self.progress_controls[index]
        duration = self.durations[index]
        progress = bernstein(controls, u)
        speed = bernstein(7*np.diff(controls), u)/duration
        acceleration = bernstein(42*np.diff(controls, n=2), u)/duration**2
        values = self._reference_outputs(index, progress if np.ndim(progress) == 0 else progress[None, :])
        state, b1, b2 = [np.asarray(value) for value in values]
        return state, b1*speed, b2*speed**2+b1*acceleration

    def derivative_bounds(self):
        """Conservative Bernstein convex-hull and source geometry bounds."""
        bounds = []
        for index, (controls, duration) in enumerate(zip(self.progress_controls, self.durations)):
            first, second, third = derivative_control_bounds(controls, 3)
            speed = float(_padded(first/duration))
            acceleration = float(_padded(second/duration**2))
            jerk = float(_padded(third/duration**3))
            b1, b2, b3 = self.path_derivative_bounds(index)[:3]
            bounds.append((b1*speed, b2*speed**2+b1*acceleration,
                           b3*speed**3+3*b2*speed*acceleration+b1*jerk))
        return _padded(np.asarray(bounds))

    def timing_lower_bound(self, limits, *, check_budget=None):
        limits = limits.validate(4)
        lower = 0.
        u = np.linspace(0., 1., 17)
        for index, controls in enumerate(self.progress_controls):
            if check_budget is not None:
                check_budget()
            progress = bernstein(controls, u)
            _, b1, b2, b3 = self.path_jet_at(index, progress[None, :])
            speed = bernstein(7*np.diff(controls), u)
            acceleration = bernstein(42*np.diff(controls, n=2), u)
            jerk = bernstein(210*np.diff(controls, n=3), u)
            velocity_peak = np.max(np.abs(b1*speed), axis=1)
            acceleration_peak = np.max(np.abs(b2*speed**2+b1*acceleration), axis=1)
            duration = max(.01, float(np.max(velocity_peak/limits.velocity_limits)),
                           float(np.sqrt(np.max(acceleration_peak/limits.acceleration_limits))))
            if limits.jerk_limits is not None:
                jerk_peak = np.max(np.abs(b3*speed**3+3*b2*speed*acceleration+b1*jerk), axis=1)
                duration = max(duration, float(np.cbrt(np.max(jerk_peak/limits.jerk_limits))))
            lower += duration
        return lower

    def _unit_time_bounds(self, index, intervals, check_budget=None, *, refine_jerk=True):
        if check_budget is not None:
            check_budget()
        bounds = self.derivative_bounds()[index]
        duration = self.durations[index]
        return tuple(bounds[k]*duration**(k+1) for k in range(3))

    def with_orientation_mode(self, mode):
        if hasattr(self, '_geometry'):
            return type(self).from_geometry(self._geometry.with_orientation_mode(mode),
                                           self.durations, self.progress_controls)
        return type(self)(self.task_nodes, self.durations, self.assets,
                          progress_controls=self.progress_controls,
                          position_constraint=self.position_constraint,
                          orientation_modes=[mode]*len(self.durations))

    @classmethod
    def concatenate(cls, segments):
        segments = list(segments)
        if segments and any(hasattr(segment, '_geometry') for segment in segments):
            geometries = [getattr(segment, '_geometry', None) for segment in segments]
            if any(geometry is None or type(geometry) is not type(geometries[0]) for geometry in geometries):
                raise ValueError('Cannot concatenate incompatible polynomial geometry families')
            joined = type(geometries[0]).concatenate(geometries)
            return cls.from_geometry(joined, np.concatenate([segment.durations for segment in segments]),
                                     np.vstack([segment.progress_controls for segment in segments]))
        bases = [TaskCurveTrajectory(segment.task_nodes, segment.durations, segment.assets,
                    position_constraint=segment.position_constraint,
                    orientation_modes=segment.orientation_modes) for segment in segments]
        joined = TaskCurveTrajectory.concatenate(bases)
        return cls(joined.task_nodes, joined.durations, joined.assets,
                   progress_controls=np.vstack([segment.progress_controls for segment in segments]),
                   position_constraint=joined.position_constraint, orientation_modes=joined.orientation_modes)

    def retimed(self, durations):
        if hasattr(self, '_geometry'):
            return type(self).from_geometry(self._geometry, durations, self.progress_controls)
        return type(self)(self.task_nodes, durations, self.assets,
                          progress_controls=self.progress_controls,
                          position_constraint=self.position_constraint, orientation_modes=self.orientation_modes)

    def as_payload(self):
        payload = super().as_payload()
        payload['progress_controls'] = self.progress_controls.tolist()
        if hasattr(self, '_geometry'):
            payload['geometry'] = self._geometry.as_payload()
        return payload

    @classmethod
    def from_payload(cls, payload, assets=None, *, resource_directory=None):
        if not isinstance(payload, dict) or payload.get('type') != cls.representation_type:
            raise ValueError('Unsupported polynomial task trajectory representation')
        values = dict(payload)
        geometry_payload = values.pop('geometry', None)
        if geometry_payload is not None:
            from simlab.motion_planning.trajectory_generators.whole_body import trajectory_from_payload
            geometry = trajectory_from_payload(geometry_payload, resource_directory)
            result = cls.from_geometry(geometry, values['durations'], values['progress_controls'])
            if result.as_payload() != payload:
                raise ValueError('Polynomial geometry metadata differs from its source')
            return result
        if 'progress_controls' not in values:
            raise ValueError('Missing polynomial timing controls')
        controls = values.pop('progress_controls')
        values['type'] = TaskCurveTrajectory.representation_type
        path = TaskCurveTrajectory.from_payload(values, assets, resource_directory=resource_directory)
        return cls(path.task_nodes, path.durations, path.assets, progress_controls=controls,
                   position_constraint=path.position_constraint, orientation_modes=path.orientation_modes)


def optimize_task_timing(path, model, limits, check_budget, *, max_iterations=30, samples_per_span=17):
    """Return a proposed timing and numerical diagnostics for final admission.

    Durations and two interior progress controls per span are optimized together.
    Failed numerical solves remain unknown. Effort collocation is only a screen.
    Budget checks surround every source batch and optimizer evaluation.
    """
    class NumericalFailure(ValueError):
        pass

    from simlab.motion_planning.trajectory_generators.smooth_task_curve import SmoothTaskTrajectory
    if type(path) not in (TaskCurveTrajectory, SmoothTaskTrajectory):
        return None, dict(status='unknown', iterations=0, message='Unsupported source geometry for polynomial timing')
    count = len(path.durations)
    if max_iterations < 1 or samples_per_span < 3:
        raise ValueError('Timing solver requires positive iterations and at least three samples')

    def construct(values):
        controls = np.tile([0., 0., 0., .3, .7, 1., 1., 1.], (count, 1))
        controls[:, 3:5] = values[count:].reshape(count, 2)
        return PolynomialTaskTrajectory.from_geometry(path, values[:count], controls)

    best_candidate = None

    def residual(values):
        nonlocal best_candidate
        check_budget()
        # SLSQP may evaluate unordered controls while approaching feasibility.
        pairs = values[count:].reshape(count, 2)
        ordered = np.sort(pairs, axis=1)
        candidate = construct(np.r_[values[:count], ordered.ravel()])
        bounds = candidate.derivative_bounds()
        derivative_limits = np.asarray([limits.velocity_limits, limits.acceleration_limits,
                                       limits.jerk_limits if limits.jerk_limits is not None else np.full(10, 1e100)])
        margins = [(derivative_limits-bounds).ravel(), (pairs[:, 1]-pairs[:, 0])]
        for index in range(count):
            check_budget()
            times = candidate.times[index]+np.linspace(0., candidate.durations[index], samples_per_span)
            times = np.minimum(times, candidate.duration)
            efforts = model.actuator_efforts_many(candidate.sample_many(times))
            check_budget()
            if not np.isfinite(efforts).all():
                raise NumericalFailure('Nonfinite nominal effort during timing optimization')
            margins.extend(((efforts-limits.effort_bounds[:, 0]).ravel(),
                            (limits.effort_bounds[:, 1]-efforts).ravel()))
        residuals = np.concatenate(margins)
        if (np.min(residuals) >= 0. and
                (best_candidate is None or candidate.duration < best_candidate.duration)):
            best_candidate = candidate
        return residuals

    initial = np.r_[path.durations, np.tile([.3, .7], count)]
    def objective(values):
        check_budget()
        return float(np.sum(values[:count]))
    try:
        result = minimize(objective, initial, method='SLSQP',
                          bounds=[(.01, None)]*count+[(0., 1.)]*(2*count),
                          constraints={'type': 'ineq', 'fun': residual},
                          options={'maxiter': max_iterations, 'ftol': 1e-7})
    except NumericalFailure as error:
        return None, dict(status='unknown', iterations=0, message=str(error))
    check_budget()
    diagnostics = dict(status='unknown', iterations=int(result.nit), message=str(result.message),
                       capability='source_task_geometry_rest_to_rest_bernstein_timing',
                       effort_evidence='collocation_screen_requires_independent_admission')
    if np.isfinite(result.x).all():
        try:
            residual(result.x)
        except NumericalFailure:
            pass
    if best_candidate is None:
        return None, diagnostics
    diagnostics['status'] = 'candidate'
    diagnostics['solver_converged'] = bool(result.success)
    return best_candidate, diagnostics
