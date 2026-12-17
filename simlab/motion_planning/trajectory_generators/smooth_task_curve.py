"""Canonical polynomial tool/arm curves in a fixed vehicle-orientation chart."""
from functools import lru_cache
from pathlib import Path

import casadi as ca
import numpy as np
from bringup.collision_geometry import upper_norm, upper_product, upper_sum
from simlab.motion_planning.trajectory_generators.polynomial_bounds import derivative_control_bounds

from simlab.motion_planning.trajectory_generators.task_curve import (
    TaskCurveTrajectory, _kernel_signature, _padded, load_task_curve_assets)


@lru_cache(maxsize=8)
def load_smooth_kernel(resource_directory):
    kernel = ca.Function.load(str(Path(resource_directory)/'whole_body/fixed_orientation_curve.casadi'))
    if kernel.name() != 'source_fixed_orientation_curve' or kernel.n_in() != 5 or kernel.n_out() != 5:
        raise ValueError('Unsupported smooth source export')
    from simlab.motion_planning.kinematics.forward import load_forward_kinematics
    from simlab.motion_planning.trajectory_generators.task_curve import validate_task_curve_source
    validate_task_curve_source(kernel, load_forward_kinematics(resource_directory))
    return kernel.expand()


class SmoothTaskTrajectory(TaskCurveTrajectory):
    representation_type = 'simlab.fixed_orientation_polynomial_curve.v1'
    geometry_capability = 'fixed_vehicle_orientation_quintic_tool_position_and_arm'

    def __init__(self, task_nodes, durations, assets, *, controls, kernel,
                 position_constraint=None, orientation_modes=None):
        controls = np.asarray(controls, float)
        if controls.shape != (len(durations), 7, 6) or not np.isfinite(controls).all():
            raise ValueError('Smooth curve requires finite 7x6 coordinate controls per span')
        self.controls = controls.copy()
        self.controls.setflags(write=False)
        self.kernel = kernel
        # Parent preparation uses the overriden source bound with this radius.
        self._smooth_preparing = True
        super().__init__(task_nodes, durations, assets, position_constraint=position_constraint,
                         orientation_modes=orientation_modes)
        orientations = self.configurations[:, 3:7]
        if any(not (np.allclose(value, orientations[0], atol=1e-12, rtol=0)
                    or np.allclose(value, -orientations[0], atol=1e-12, rtol=0)) for value in orientations):
            raise ValueError('Smooth source chart requires fixed vehicle orientation')
        self.orientation = orientations[0].copy()
        expected = np.c_[self.task_nodes[:, :3], self.task_nodes[:, 7:]]
        if (not np.allclose(controls[:, :, 0], expected[:-1], atol=1e-12, rtol=0)
                or not np.allclose(controls[:, :, -1], expected[1:], atol=1e-12, rtol=0)):
            raise ValueError('Smooth controls disagree with endpoint coordinates')
        joint_bounds = np.asarray(assets.geometry['joint_limits'])
        if (np.any(controls[:, 3:, :] < joint_bounds[:, 0, None])
                or np.any(controls[:, 3:, :] > joint_bounds[:, 1, None])):
            raise ValueError('Smooth arm control hull exceeds source joint limits')
        if self.position_constraint is not None:
            center = np.asarray(self.position_constraint['center'])
            if np.any(np.linalg.norm(controls[:, :3, :]-center[None, :, None], axis=1)
                      > self.position_constraint['radius']):
                raise ValueError('Smooth tool control hull leaves the required region')
        self.source_signature += ':'+_kernel_signature(kernel)
        self._smooth_preparing = False
        self._coarse = tuple(self._coarse_bounds(i) for i in range(len(durations)))

    def _evaluate(self, index, progress):
        values = self.kernel(progress, self.controls[index], self.orientation, self._mount, self._tip)
        if any(not np.isfinite(np.asarray(value)).all() for value in values):
            raise ValueError('Smooth source returned nonfinite jets')
        return values

    def _reference_outputs(self, index, progress):
        return self._evaluate(index, progress)[:3]

    def path_tangent_at(self, segment_index, progress):
        if self._smooth_preparing:
            return TaskCurveTrajectory.path_tangent_at(self, segment_index, progress)
        values = self.path_jet_at(segment_index, progress)
        return values[:2]

    def _coarse_bounds(self, index):
        if self._smooth_preparing:
            return TaskCurveTrajectory._coarse_bounds(self, index)
        derivatives = derivative_control_bounds(self.controls[index], 4)
        g1, g2, g3, g4 = [upper_sum(value[3:]) for value in derivatives]
        g1_squared = upper_product(g1, g1)
        g1_cubed = upper_product(g1_squared, g1)
        bell = [g1, upper_sum((g1_squared, g2)),
                upper_sum((g1_cubed, upper_product(3., upper_product(g1, g2)), g3)),
                upper_sum((upper_product(g1_cubed, g1),
                           upper_product(6., upper_product(g1_squared, g2)),
                           upper_product(3., upper_product(g2, g2)),
                           upper_product(4., upper_product(g1, g3)), g4))]
        radius = float(_padded(self._evaluate(index, 0.)[-1]).item())
        bounds = []
        for derivative, rotation_bound in zip(derivatives, bell):
            linear = upper_sum((upper_norm(derivative[:3]), upper_product(radius, rotation_bound)))
            bounds.append(_padded(np.r_[[linear]*3, np.zeros(3), derivative[3:]]))
        return tuple(bounds)

    def vehicle_rotation_is_geodesic(self, segment_index):
        return True

    def arm_position_bounds(self, segment_index):
        controls = self.controls[segment_index, 3:, :]
        return np.column_stack((controls.min(axis=1), controls.max(axis=1)))

    def constant_arm_position_bounds(self, segment_index):
        return None

    def with_orientation_mode(self, mode):
        if mode != 'vehicle':
            raise ValueError('Smooth source chart requires the vehicle orientation guide')
        return self.retimed(self.durations)

    @classmethod
    def concatenate(cls, segments):
        segments = list(segments)
        if not segments:
            raise ValueError('Cannot concatenate an empty smooth path')
        for first, second in zip(segments[:-1], segments[1:]):
            if (first.source_signature != second.source_signature
                    or first.position_constraint != second.position_constraint
                    or not np.array_equal(first.configurations[-1], second.configurations[0])):
                raise ValueError('Smooth spans require matching boundaries and source identity')
        return cls(np.vstack([segments[0].task_nodes]+[s.task_nodes[1:] for s in segments[1:]]),
                   np.concatenate([s.durations for s in segments]), segments[0].assets,
                   controls=np.concatenate([s.controls for s in segments]), kernel=segments[0].kernel,
                   position_constraint=segments[0].position_constraint,
                   orientation_modes=sum((s.orientation_modes for s in segments), ()))

    def retimed(self, durations):
        return type(self)(self.task_nodes, durations, self.assets, controls=self.controls,
                         kernel=self.kernel, position_constraint=self.position_constraint,
                         orientation_modes=self.orientation_modes)

    def as_payload(self):
        payload = super().as_payload()
        payload['controls'] = self.controls.tolist()
        return payload

    @classmethod
    def from_payload(cls, payload, assets=None, *, resource_directory=None):
        expected = {'type', 'task_nodes', 'durations', 'source_signature', 'position_constraint', 'orientation_modes', 'controls'}
        if not isinstance(payload, dict) or set(payload) != expected or payload.get('type') != cls.representation_type:
            raise ValueError('Unsupported smooth source trajectory')
        if resource_directory is None:
            raise ValueError('Smooth source decoding requires resource directory')
        assets = assets or load_task_curve_assets(str(Path(resource_directory).resolve()))
        result = cls(payload['task_nodes'], payload['durations'], assets,
                     controls=payload['controls'], kernel=load_smooth_kernel(str(resource_directory)),
                     position_constraint=payload['position_constraint'], orientation_modes=payload['orientation_modes'])
        if result.source_signature != payload['source_signature']:
            raise ValueError('Smooth source identity changed')
        return result


def smooth_task_route(path, resource_directory):
    """Propose a single source Bezier span through the route's control polygon.

    Admission must validate this new geometry before timing or issuing it.
    Fixed vehicle orientation is the supported chart for this constructor.
    """
    if type(path) is not TaskCurveTrajectory or len(path.task_nodes) < 3:
        return None
    orientation = path.configurations[0, 3:7]
    if any(not (np.allclose(value, orientation, atol=1e-12, rtol=0)
                or np.allclose(value, -orientation, atol=1e-12, rtol=0))
           for value in path.configurations[:, 3:7]):
        return None
    coordinates = np.c_[path.task_nodes[:, :3], path.task_nodes[:, 7:]]
    locations = np.linspace(0., 1., len(coordinates))
    controls = np.array([np.interp(np.linspace(0., 1., 6), locations, column)
                         for column in coordinates.T])
    return SmoothTaskTrajectory(path.task_nodes[[0, -1]], [path.duration], path.assets,
        controls=[controls], kernel=load_smooth_kernel(str(resource_directory)),
        position_constraint=path.position_constraint, orientation_modes=['vehicle'])
