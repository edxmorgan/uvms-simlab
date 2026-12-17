"""Arm-base position IK using the same exported FK as the controller."""
from pathlib import Path
import threading
import time
import casadi as ca
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import qmc

from .base import ManipulatorIKTemplate, ManipulatorIKRequest, IKResult, IKStatus, finite_vector


class ManipulatorPositionIK(ManipulatorIKTemplate):
    """Bounded position IK with measured-posture priority and model-based retries."""
    registry_name = 'manipulator_position'

    def __init__(self, resource_directory):
        self.lock = threading.Lock()
        self.fk = ca.Function.load(str(Path(resource_directory) / 'model_functions/arm/fk_eval.casadi'))
        joints, tip = ca.MX.sym('joints', 4), ca.MX.sym('tip', 6)
        position = self.fk(joints, np.zeros(6), np.zeros(6), tip)[-1][:3]
        self.position = ca.Function('arm_position', [joints, tip], [position])
        self.position_jacobian = ca.Function('arm_position_jacobian', [joints, tip],
                                             [ca.jacobian(position, joints)])
        # Retry seeds span the actuator box; FK ranks them only if the measured
        # posture's local solve fails. They are never intermediate commands.
        self.unit_seeds = qmc.Sobol(4, scramble=False).random_base2(6)
        self.seed_positions = self.position.map(len(self.unit_seeds))

    def solve_request(self, request):
        if not isinstance(request, ManipulatorIKRequest):
            return IKResult(IKStatus.INVALID_INPUT, message='Expected arm-base position request')
        try:
            target = finite_vector(request.target_position, 3, 'target')
            q, lower, upper = (finite_vector(getattr(request, key), 4, key)
                               for key in ('q', 'lower', 'upper'))
            tip = finite_vector(request.tip, 6, 'tip')
            if np.any(lower >= upper):
                raise ValueError('Invalid actuator bounds')
            if not np.isfinite(request.position_tolerance) or request.position_tolerance <= 0:
                raise ValueError('Position tolerance must be finite and positive')
        except (ValueError, TypeError) as error:
            return IKResult(IKStatus.INVALID_INPUT, message=str(error))
        start = time.monotonic()
        attempts = []
        try:
            def position_error(joints):
                return finite_vector(np.asarray(self.position(joints, tip)).ravel(), 3, 'FK position') - target

            def residual(joints):
                # Resolve position-only redundancy toward the measured posture.
                return np.r_[position_error(joints), 1e-5 * (joints-q)]

            def jacobian(joints):
                return np.vstack((np.asarray(self.position_jacobian(joints, tip)), 1e-5*np.eye(4)))

            best_error = np.inf
            with self.lock:
                seeds = [np.clip(q, lower, upper)]
                for attempt in range(5):
                    if attempt == 1:
                        pool = lower + self.unit_seeds*(upper-lower)
                        positions = np.asarray(self.seed_positions(pool.T,
                            np.repeat(tip[:, None], len(pool), axis=1))).T
                        nearest = np.argsort(np.linalg.norm(positions-target, axis=1))[:4]
                        seeds.extend(pool[nearest])
                    # Bounds constrain commands, not observations. Keep the
                    # measured q unchanged in the posture objective.
                    result = least_squares(residual, seeds[attempt], jac=jacobian,
                        bounds=(lower, upper), max_nfev=100,
                        ftol=1e-10, xtol=1e-10, gtol=1e-10)
                    error = float(np.linalg.norm(position_error(result.x)))
                    best_error = min(best_error, error)
                    attempts.append(dict(position_error_m=error, solver_status=int(result.status),
                                         evaluations=result.nfev,
                                         active_bounds=result.active_mask.tolist()))
                    diagnostics = dict(position_error_m=error, attempts=list(attempts),
                        elapsed_seconds=time.monotonic()-start, target_xyz=target.tolist(),
                        measured_joints=q.tolist())
                    if (result.success and error <= request.position_tolerance
                            and np.isfinite(result.x).all()
                            and np.all(result.x >= lower) and np.all(result.x <= upper)):
                        return IKResult(IKStatus.SUCCESS, joints=tuple(result.x),
                            guarantees=frozenset({'finite_solution', 'joint_limits', 'position_endpoint'}),
                            diagnostics=diagnostics)
            diagnostics['position_error_m'] = best_error
            return IKResult(IKStatus.FAILED,
                message=(f'Arm IK could not validate target within bounds after {len(attempts)} attempts: '
                         f'best position error {best_error:.4f} m; '
                         f'target_xyz={target.tolist()}, measured_joints={q.tolist()}, '
                         f'last_solver_status={attempts[-1]["solver_status"]}, '
                         f'active_bounds={attempts[-1]["active_bounds"]}'),
                diagnostics=diagnostics)
        except (ValueError, RuntimeError) as error:
            return IKResult(IKStatus.FAILED, message=str(error),
                            diagnostics=dict(attempts=attempts, elapsed_seconds=time.monotonic()-start))
