"""Single decoder for disturbance feedback shared by robot state and read-only tools."""
import math
import numpy as np

VEHICLE_COMPONENTS = ('force.x', 'force.y', 'force.z', 'torque.x', 'torque.y', 'torque.z')
ARM_COMPONENTS = tuple('torque.' + axis for axis in 'edcb')


def disturbance_state(fields, stamp, *, arm=False):
    """Decode posterior telemetry without substituting truth or missing data.

    Vehicle components use the same body axes as body_vel (N, N m).
    Arm components are generalized torques in e,d,c,b order (N m).
    Validity belongs to this sample, not to future reads: consumers use
    posterior_stamp_ns for control age; stamp_ns is only the message time.
    Process covariance is the EKF's continuous density, not a tuner default.
    Covariance is posterior uncertainty, not a certified error bound.
    """
    axes = tuple('edcb') if arm else None
    components = ARM_COMPONENTS if arm else VEHICLE_COMPONENTS
    n = len(components)
    mean = tuple(fields.get('estimated_disturbance.' + key, float('nan'))
                 for key in components)
    def matrix_snapshot(prefix):
        matrix = np.asarray([[fields.get(f'{prefix}.{i}.{j}', float('nan'))
                              for j in range(n)] for i in range(n)])
        if (not np.isfinite(matrix).all() or np.any(np.diag(matrix) < 0.)
                or not np.allclose(matrix, matrix.T, rtol=1e-9, atol=1e-12)):
            return None
        tolerance = 32*np.finfo(float).eps*np.linalg.norm(matrix, ord=np.inf)
        try:
            if np.linalg.eigvalsh(matrix*.5+matrix.T*.5)[0] < -tolerance:
                return None
        except np.linalg.LinAlgError:
            return None
        return tuple(tuple(row) for row in matrix)

    covariance = matrix_snapshot('estimated_disturbance.covariance')
    process_covariance = matrix_snapshot('estimated_disturbance.process_covariance')
    mean_available = bool(np.isfinite(mean).all())
    sec = fields.get('estimated_disturbance.posterior_time.sec', float('nan'))
    ns = fields.get('estimated_disturbance.posterior_time.nanosec', float('nan'))
    posterior_stamp = (int(sec)*1_000_000_000 + int(ns)
                       if math.isfinite(sec) and math.isfinite(ns)
                       and sec >= 0 and sec == int(sec) and 0 <= ns < 1_000_000_000
                       and ns == int(ns) else None)
    generation = fields.get('estimated_disturbance.generation', float('nan'))
    generation = int(generation) if math.isfinite(generation) and generation >= 0 and generation == int(generation) else None
    coordinates = fields.get('estimated_disturbance.coordinates')
    frame = ('arm_joint_edcb' if arm else 'vehicle_body_frd') if coordinates == (2. if arm else 1.) else None
    component_status = []
    for axis in axes or ():
        if fields.get('estimator_joint_locked.' + axis) == 1.:
            status = 'joint locked / unobservable'
        elif fields.get('estimator_joint_at_limit.' + axis) == 1.:
            status = 'joint stop / unobservable'
        elif (fields.get('estimator_disturbance_observable.' + axis) != 1.
              or fields.get('estimator_joint_locked.' + axis) != 0.
              or fields.get('estimator_joint_at_limit.' + axis) != 0.):
            status = 'disturbance unobservable'
        else:
            status = 'estimate valid'
        component_status.append(status)
    observable = tuple(s == 'estimate valid' for s in component_status) if arm else None
    return dict(
        mean=mean if mean_available else None,
        covariance=covariance,
        process_covariance_rate=process_covariance,
        posterior_stamp_ns=posterior_stamp, generation=generation, frame=frame,
        valid=fields.get('estimator_valid') == 1. and mean_available and covariance is not None,
        observable=observable,
        component_status=tuple(component_status) if arm else None,
        components=components,
        stamp_ns=stamp.sec * 1_000_000_000 + stamp.nanosec,
    )


def disturbance_component(snapshot, index, *, age=0.):
    """Common validity/observability selection for read-only consumers.

    Returns (mean, marginal sigma, status). No diagonal-covariance fallback.
    Age is supplied by the consumer's feedback clock, in seconds.
    """
    if not math.isfinite(age) or not 0. <= age < .5:
        return math.nan, math.nan, 'estimate stale/unavailable'
    if snapshot is None or not snapshot['valid']:
        return math.nan, math.nan, 'estimate invalid/unavailable'
    if snapshot['observable'] is not None and not snapshot['observable'][index]:
        return math.nan, math.nan, snapshot['component_status'][index]
    return (snapshot['mean'][index], math.sqrt(snapshot['covariance'][index][index]),
            'estimate valid')

