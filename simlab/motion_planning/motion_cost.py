"""Shared, dimensioned costs for the exact timed reference being compared.

The accumulated motion term is the existing compound planning metric integrated
along the curve. Heading is a declared preference, separate from endpoint and
path constraints. Numerical quadrature ranks candidates; it is not a safety
certificate or a claim of global optimality.
"""
from dataclasses import dataclass, replace

import numpy as np
from scipy.spatial.transform import Rotation
from simlab.motion_planning.whole_body import DEFAULT_HEADING_PREFERENCE_WEIGHT


_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(12)
_FLU_FROM_FRD = np.array([1., -1., -1.])


def endpoint_cost_lower_bound(start, goal, limits, motion_weights):
    """Necessary motion/time cost before preparing a continuous connection.

    Metric path variation dominates endpoint metric distance. Velocity bounds
    give necessary translation/rotation times; arm progress in the supported
    rest-to-rest primitives additionally has the exact quintic bounds. Heading
    loss is nonnegative and is deliberately omitted from this lower bound.
    This bound never admits a trajectory or replaces its source certification.
    """
    first, last = np.asarray(start, float), np.asarray(goal, float)
    rates = np.asarray(limits.velocity_limits, float)
    weights = np.asarray(motion_weights, float)
    delta = last-first
    distance = float(np.linalg.norm(delta[:3]))
    angle = float((Rotation.from_quat(first[[4,5,6,3]]).inv()
        *Rotation.from_quat(last[[4,5,6,3]])).magnitude())
    arm = np.abs(delta[7:])
    duration = max(.01,distance/np.linalg.norm(rates[:3]),angle/np.linalg.norm(rates[3:6]))
    if arm.size:
        duration = max(duration,float(np.max(1.875*arm/rates[6:])),
            float(np.sqrt(np.max((10./np.sqrt(3.))*arm/limits.acceleration_limits[6:]))))
    if arm.size and limits.jerk_limits is not None:
        duration = max(duration,float(np.cbrt(np.max(60.*arm/limits.jerk_limits[6:]))))
    motion = (np.sqrt(weights[0])*distance/min(rates[:3])
        +np.sqrt(weights[2])*angle/min(rates[3:6])
        +np.sqrt(weights[1])*np.linalg.norm(arm/rates[6:]))
    # Preserve lower-bound ordering despite norm/rotation round-off at equality.
    return max(0.,float(duration+motion)*(1.-1e-10)-1e-9)


@dataclass(frozen=True)
class TrajectoryCost:
    duration: float
    motion: float
    heading_loss: float
    heading_penalty: float
    translation_length: float = 0.
    angular_length: float = 0.

    @property
    def total(self):
        return self.duration+self.motion+self.heading_penalty

    def retimed(self, duration):
        """Positive reparameterization preserves geometric accumulated costs."""
        if not np.isfinite(duration) or duration <= 0:
            raise ValueError('Cost duration must be finite and positive')
        return replace(self, duration=float(duration))

    def as_payload(self):
        return dict(duration=self.duration, motion=self.motion,
                    heading_loss=self.heading_loss, heading_penalty=self.heading_penalty,
                    translation_length=self.translation_length, angular_length=self.angular_length,
                    total=self.total)


def trajectory_cost(trajectory, limits, motion_weights, *, heading_mode='free',
                    heading_preference_weight=DEFAULT_HEADING_PREFERENCE_WEIGHT):
    """Score actual curve samples using common vehicle/arm motion semantics.

    The group-additive metric charges angular/joint motion even when it fits
    inside time required by another component. Its scales/weights match the
    existing normalized compound RRT metric. Upright preference remains owned
    by the source endpoint policy and the path operating constraint.
    """
    weights = np.asarray(motion_weights, dtype=float)
    rates = np.asarray(limits.velocity_limits, dtype=float)
    strength = float(heading_preference_weight)
    if (weights.shape != (4,) or not np.isfinite(weights).all() or np.any(weights <= 0)
            or rates.ndim != 1 or len(rates) < 6 or not np.isfinite(rates).all()
            or np.any(rates <= 0) or not np.isfinite(strength) or strength < 0):
        raise ValueError('Motion cost requires positive metric weights/rates and nonnegative heading preference')
    times = np.asarray(trajectory.times, float)
    if (times.ndim != 1 or len(times) < 2 or times[0] != 0
            or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)):
        raise ValueError('Motion cost requires a strictly increasing timed curve')
    linear_scale, angular_scale = np.min(rates[:3]), np.min(rates[3:6])
    horizontal_scale = np.min(rates[:2])
    from simlab.motion_planning.trajectory_generators.whole_body import WholeBodyTrajectory
    if isinstance(trajectory, WholeBodyTrajectory):
        # This representation has straight translation/arm edges and a shortest
        # SO(3) geodesic. Integrate its geometry directly, independent of timing.
        motion = translation = angular = loss = 0.
        progress, quadrature = .5*(_NODES+1.), .5*_WEIGHTS
        for index, (delta, phi) in enumerate(zip(np.diff(trajectory.configurations, axis=0),
                                                trajectory.rotation_vectors)):
            distance, angle = np.linalg.norm(delta[:3]), np.linalg.norm(phi)
            translation += distance
            angular += angle
            motion += (np.sqrt(weights[0])*distance/linear_scale
                + np.sqrt(weights[2])*angle/angular_scale
                + np.sqrt(weights[1])*np.linalg.norm(delta[7:]/rates[6:]))
            if heading_mode == 'path_heading' and strength and np.linalg.norm(delta[:2]):
                rotations = trajectory.rotations[index]*Rotation.from_rotvec(progress[:,None]*phi)
                forwards = rotations.apply(np.tile([1.,0.,0.],(len(progress),1)))[:,:2]
                norms = np.linalg.norm(forwards,axis=1)
                if np.any(norms <= 1e-9):
                    raise ValueError('Travel-heading preference has no horizontal forward direction')
                loss += float(np.linalg.norm(delta[:2])-quadrature@(forwards/norms[:,None]@delta[:2]))
        loss = max(0.,loss)
        return TrajectoryCost(float(trajectory.duration),float(motion),loss,strength*loss/horizontal_scale,
                              float(translation),float(angular))
    if hasattr(trajectory, 'path_tangent_at'):
        motion = translation = angular = loss = 0.
        progress, quadrature = .5*(_NODES+1.), .5*_WEIGHTS
        for index in range(len(times)-1):
            configurations, tangent = trajectory.path_tangent_at(index,progress[None,:])
            body, arm = tangent[:6].T, tangent[6:].T
            speeds, turns = np.linalg.norm(body[:,:3],axis=1), np.linalg.norm(body[:,3:],axis=1)
            translation += float(quadrature@speeds)
            angular += float(quadrature@turns)
            motion += float(quadrature@(np.sqrt(weights[0])*speeds/linear_scale
                + np.sqrt(weights[2])*turns/angular_scale
                + np.sqrt(weights[1])*np.linalg.norm(arm/rates[6:],axis=1)))
            if heading_mode == 'path_heading' and strength:
                rotations = Rotation.from_quat(configurations[[4,5,6,3]].T)
                forward = rotations.apply(np.tile([1.,0.,0.],(len(progress),1)))[:,:2]
                norms = np.linalg.norm(forward,axis=1)
                if np.any(norms <= 1e-9):
                    raise ValueError('Travel-heading preference has no horizontal forward direction')
                velocity = rotations.apply(body[:,:3]*_FLU_FROM_FRD)[:,:2]
                loss += float(quadrature@np.maximum(0.,np.linalg.norm(velocity,axis=1)
                    - np.sum(forward/norms[:,None]*velocity,axis=1)))
        loss = max(0.,loss)
        return TrajectoryCost(float(trajectory.duration),float(motion),loss,strength*loss/horizontal_scale,
                              float(translation),float(angular))
    motion = loss = translation = angular = 0.
    for left, right in zip(times[:-1], times[1:]):
        half = (right-left)/2
        for node, weight in zip(_NODES, _WEIGHTS):
            reference = trajectory.sample(float((left+right)/2+half*node))
            body = np.asarray(reference.body_velocity)
            arm = np.asarray(reference.arm_velocity)
            translation += half*weight*np.linalg.norm(body[:3])
            angular += half*weight*np.linalg.norm(body[3:])
            motion += half*weight*(
                np.sqrt(weights[0])*np.linalg.norm(body[:3])/linear_scale
                + np.sqrt(weights[2])*np.linalg.norm(body[3:])/angular_scale
                + np.sqrt(weights[1])*np.linalg.norm(arm/rates[6:]))
            if heading_mode == 'path_heading' and strength:
                rotation = Rotation.from_quat(np.asarray(reference.vehicle_pose)[[4, 5, 6, 3]])
                forward = rotation.apply([1., 0., 0.])[:2]
                horizontal_norm = np.linalg.norm(forward)
                if horizontal_norm <= 1e-9:
                    raise ValueError('Travel-heading preference has no horizontal forward direction')
                velocity = rotation.apply(body[:3]*_FLU_FROM_FRD)[:2]
                loss += half*weight*max(0., float(np.linalg.norm(velocity)
                                               - np.dot(forward/horizontal_norm, velocity)))
    penalty = strength*loss/horizontal_scale
    return TrajectoryCost(float(trajectory.duration), float(motion), float(loss), float(penalty),
                          float(translation), float(angular))
