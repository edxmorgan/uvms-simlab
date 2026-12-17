"""SE(3) endpoint IK. Returned configurations are not collision-checked paths."""
from pathlib import Path
import threading
import time
from scipy.spatial.transform import Rotation
import casadi as ca
import numpy as np
from simlab.motion_planning.kinematics.inverse.base import WholeBodyIKTemplate, vehicle_position_bounds, horizontal_heading
from simlab.motion_planning.kinematics.forward import load_forward_kinematics


def aligned_target_rotation(marker_rotation, axis):
    """Point tool +Z along the selected marker axis, with deterministic roll.

    Keep marker +X as tool +X where perpendicular; for marker X alignment,
    use marker +Y as tool +X. All three choices are proper rotations.
    """
    axis = np.asarray(axis, dtype=float)
    if axis.shape != (3,) or not any(np.array_equal(axis, a) for a in np.eye(3)):
        raise ValueError('IK alignment axis must be +X, +Y or +Z')
    x = np.array([0., 1., 0.]) if axis[0] == 1 else np.array([1., 0., 0.])
    return np.asarray(marker_rotation) @ np.column_stack((x, np.cross(axis, x), axis))



class _ReducedKernel:
    """Numerical adapter; all reduced coordinates/equations live in the export."""
    def __init__(self, bundle):
        self.bundle = bundle
        self.kernels = {flag:bundle.get_function('reduced_endpoint_'+str(int(flag)))
                        for flag in (False, True)}
        self.decode = bundle.get_function('endpoint_configuration')
        self.last_stats = {}

    def get_function(self, name):
        return self.bundle.get_function(name)

    def __call__(self, *, x0, p, lbx, ubx):
        heading = bool(p[44])
        kernel = self.kernels[heading]
        low, high = np.r_[0.,0.,lbx[:3]], np.r_[np.inf,np.inf,ubx[:3]]
        if heading:
            low, high = np.r_[low,0.,0.], np.r_[high,0.,np.inf]
        result = kernel(x0=np.asarray(x0)[7:], p=p, lbx=lbx[7:], ubx=ubx[7:],
                        lbg=low, ubg=high)
        self.last_stats = kernel.stats()
        return dict(x=self.decode(result['x'],p), f=result['f'])

    def stats(self):
        return self.last_stats


class EndpointIK(WholeBodyIKTemplate):
    """One source kernel and posture-first policy for every task endpoint."""
    registry_name = 'whole_body_endpoint'

    def __init__(self, resource_directory):
        from simlab.motion_planning.whole_body import endpoint_policy_settings, whole_body_defaults
        root = Path(resource_directory)
        bundle = ca.Function.load(str(root/'whole_body/endpoint_ik_ipopt.casadi'))
        if bundle.name() != 'endpoint_ik_bundle':
            raise ValueError('Endpoint IK export is stale; regenerate the reduced bundle and rebuild SimLab')
        self.solver = _ReducedKernel(bundle)
        self.objective = self.solver.get_function('nlp_f')
        self.constraints = self.solver.get_function('nlp_g')
        self.defaults = endpoint_policy_settings(root)
        profile = whole_body_defaults(root)
        self.posture_tolerance = float(profile['posture_tolerance'])
        self.branch_limit = profile['endpoint_search_branches']
        self.time_budget = profile['endpoint_search_time_budget']
        self.fk = load_forward_kinematics(root)
        self.lock = threading.Lock()
        self.last_report = {}

    def solve(self, q, world_pose, target_position, target_rotation, base, tip,
              lower, upper, position_tolerance=.01, orientation_tolerance=.05, base_align_weight=0., vehicle_bounds=None,
              max_vehicle_tilt=None, motion_scales=None, motion_weights=None, time_budget=None, return_all=False, vehicle_heading=None,
              branch_limit=None, candidate_filter=None):
        self.last_report = {}
        q, world, lower, upper = [np.asarray(v, dtype=float).reshape(-1)
                                  for v in (q, world_pose, lower, upper)]
        if q.shape != (4,) or world.shape != (6,) or lower.shape != (4,) or upper.shape != (4,):
            raise ValueError('Invalid IK configuration dimensions')
        if not np.isfinite(np.r_[q, world, lower, upper]).all() or np.any(lower >= upper):
            raise ValueError('Measured configuration or joint bounds are invalid')
        heading = horizontal_heading(vehicle_heading)
        rot = Rotation.from_matrix(target_rotation)
        measured = np.r_[world[:3], Rotation.from_euler('xyz',world[3:]).as_quat()[[3,0,1,2]], q]
        goal = np.r_[target_position, rot.as_quat()[[3,0,1,2]]]
        if not np.isfinite(base_align_weight) or base_align_weight < 0:
            raise ValueError('Arm/base alignment weight must be finite and nonnegative')
        maximum = self.defaults['max_vehicle_tilt'] if max_vehicle_tilt is None else float(max_vehicle_tilt)
        scales = np.asarray(self.defaults['motion_scales'] if motion_scales is None else motion_scales, float)
        weights = np.asarray(self.defaults['motion_weights'] if motion_weights is None else motion_weights, float)
        if (scales.shape != (8,) or weights.shape != (4,)
                or not np.isfinite(np.r_[scales, weights, maximum]).all()
                or np.any(scales <= 0) or np.any(weights <= 0) or not 0 < maximum < np.pi/2):
            raise ValueError('IK requires positive scales/preferences and a finite upright bound')
        time_budget = self.time_budget if time_budget is None else time_budget
        branch_limit = self.branch_limit if branch_limit is None else branch_limit
        if not np.isfinite(time_budget) or time_budget <= 0:
            raise ValueError('IK time budget must be positive')
        if isinstance(branch_limit, bool) or not isinstance(branch_limit, int) or branch_limit < 1:
            raise ValueError('IK branch limit must be a positive integer')
        # Canonical source contract: the final two parameters select the
        # objective phase and cap the source-owned posture value.
        parameters = np.r_[measured, goal, base, tip, base_align_weight, maximum, scales, weights,
                           [0., 1., 0.] if heading is None else [1., *heading], 0., 0.]
        if not np.isfinite(parameters).all():
            raise ValueError('Nonfinite IK input')
        bounds = (np.array([[-np.inf, np.inf]]*3) if vehicle_bounds is None
                  else vehicle_position_bounds(vehicle_bounds))
        lbx, ubx = np.r_[bounds[:, 0],[-1.]*4,lower], np.r_[bounds[:, 1],[1.]*4,upper]
        attempts, details = [], []
        started = time.monotonic()
        deadline = started+time_budget
        report = self.last_report = dict(policy='posture_then_motion', parameterization='arm4_exact_pose',
            derivative_method='exact', attempts=attempts,
            attempt_details=details, valid_candidates=0, base_align_weight=float(base_align_weight),
            heading_xy=None if heading is None else heading.tolist(), reference_tilt_bound_rad=maximum,
            posture_tolerance=self.posture_tolerance, branch_limit=branch_limit)
        admission_cache = {}
        report['admission_rejections'] = []

        def admitted(candidate):
            if candidate_filter is None:
                return True
            key = candidate['candidate_id']
            if key not in admission_cache:
                result = candidate_filter(candidate['z'].copy())
                ok, reason = result if isinstance(result, tuple) else (bool(result), 'endpoint admission rejected')
                admission_cache[key] = bool(ok)
                if not ok:
                    report['admission_rejections'].append(dict(candidate_id=key, reason=reason))
            return admission_cache[key]

        def evaluate(z, cap):
            z = np.asarray(z, float).reshape(-1).copy()
            if z.shape != (11,) or not np.isfinite(z).all() or abs(np.linalg.norm(z[3:7])-1) > 1e-6:
                raise ValueError('nonfinite solution or nonunit quaternion')
            if np.any(z[7:] < lower-1e-9) or np.any(z[7:] > upper+1e-9):
                raise ValueError('joint limits')
            if np.any(z[:3] < bounds[:,0]-1e-9) or np.any(z[:3] > bounds[:,1]+1e-9):
                raise ValueError('vehicle position bounds')
            z[3:7] /= np.linalg.norm(z[3:7])
            params = parameters.copy(); params[-2:] = [0., 0. if cap is None else cap]
            g = np.asarray(self.constraints(z, params), float).ravel()
            if not np.isfinite(g).all() or np.max(np.abs(g[np.r_[0:7,8]])) > 1e-6:
                raise ValueError('source pose/heading equalities')
            if np.min(g[[7,9]]) < -1e-8:
                raise ValueError('reference tilt or directed heading bound')
            posture = float(self.objective(z, params))
            params[-2] = 1.
            motion = float(self.objective(z, params))
            if not np.isfinite(posture+motion) or (cap is not None and posture > cap+1e-8):
                raise ValueError('posture priority cap')
            pose = np.r_[z[:3], Rotation.from_quat(z[[4,5,6,3]]).as_euler('xyz')]
            actual = np.asarray(self.fk(z[7:],base,pose,tip)[-1], float).ravel()
            pe = float(np.linalg.norm(actual[:3]-goal[:3]))
            oe = float((rot.inv()*Rotation.from_quat(actual[[4,5,6,3]])).magnitude())
            if not np.isfinite(pe+oe) or pe > position_tolerance or oe > orientation_tolerance:
                raise ValueError('tool pose tolerance')
            return dict(z=z, pose=pose, joints=z[7:].copy(), posture=max(0.,posture), motion=max(0.,motion),
                        position_error_m=pe, orientation_error_rad=oe, tool_pose_world_xyz_quat_wxyz=actual.tolist())

        def attempt(seed, phase, cap):
            if time.monotonic() >= deadline:
                return None
            params = parameters.copy(); params[-2:] = [phase, cap]
            detail = dict(phase='posture' if phase == 0 else 'motion', accepted_candidate=False,
                          seed_configuration_world_xyz_quat_wxyz_arm=np.asarray(seed).tolist())
            details.append(detail)
            try:
                result = self.solver(x0=seed, p=params, lbx=lbx, ubx=ubx)
                stats = self.solver.stats(); status = str(stats.get('return_status','unknown'))
                attempts.append(status)
                raw = np.asarray(result['x'], float).ravel(); objective = float(result['f'])
                detail.update(status=status, iterations=int(stats.get('iter_count') or 0),
                    objective=objective if np.isfinite(objective) else None,
                    solution_configuration_world_xyz_quat_wxyz_arm=raw.tolist() if np.isfinite(raw).all() else None)
                if not stats.get('success',False):
                    raise ValueError('solver reported failure')
                candidate = evaluate(raw, None if phase == 0 else cap)
                candidate['candidate_id'] = f'candidate_{len(details):03d}'
                detail.update(accepted_candidate=True, posture=candidate['posture'], motion=candidate['motion'],
                    position_error_m=candidate['position_error_m'], orientation_error_rad=candidate['orientation_error_rad'],
                    tool_pose_world_xyz_quat_wxyz=candidate['tool_pose_world_xyz_quat_wxyz'],
                    active_lower_joint_slots=np.flatnonzero(raw[7:] <= lower+1e-6).tolist(),
                    active_upper_joint_slots=np.flatnonzero(raw[7:] >= upper-1e-6).tolist())
                return candidate
            except (RuntimeError, ValueError) as error:
                if 'status' not in detail:
                    detail['status'] = 'solver_exception'; attempts.append('solver_exception')
                detail['rejection'] = str(error)
                return None

        with self.lock:
            # A strict feasibility check plus P≈0 and D=0 certifies the current
            # point within the shared tolerance. This is not a cached goal or
            # the broad arrival tolerance: actual tracking errors are re-solved.
            try:
                current = evaluate(measured, self.posture_tolerance)
                params = parameters.copy(); params[-2:] = [0., self.posture_tolerance]
                residual = np.asarray(self.constraints(measured, params), float).ravel()
                if np.max(np.abs(residual[np.r_[0:7,8]])) <= 1e-8 and current['motion'] <= 1e-12:
                    current['candidate_id'] = 'current'
                    chosen = current; candidates = [current]
                    report.update(status='already_optimal_within_tolerance', posture_cap=self.posture_tolerance)
                else:
                    current = None
            except ValueError:
                current = None
            if current is None:
                from scipy.stats import qmc
                initial = measured.copy()
                initial[7:] = np.clip(q, lower, upper)
                # Numerical seeds cover every arm coordinate, including elbow.
                # Vehicle coordinates are decoded from each arm seed and the exact task pose.
                def seed_configurations():
                    yield initial
                    for values in ([.5,.9,.97,.9], [.5,.1,.5,.9], [.5,.9,.1,.1]):
                        seed = initial.copy(); seed[7:] = lower+np.asarray(values)*(upper-lower)
                        yield seed
                    # The captured time budget bounds feasibility discovery.
                    # A finite Sobol prefix must not declare search exhaustion
                    # while time remains; continue the same deterministic
                    # low-discrepancy sequence without reseeding or duplication.
                    sequence = qmc.Sobol(4, scramble=True, seed=43)
                    while True:
                        values = .05+.9*sequence.random(1)[0]
                        seed = initial.copy(); seed[7:] = lower+values*(upper-lower)
                        yield seed
                seeds = iter(seed_configurations())
                primary = []
                primary_keys = set()
                primary_deadline = started+.65*time_budget
                report['feasibility_starts'] = 0
                while (time.monotonic() < deadline
                       and (not primary or time.monotonic() < primary_deadline)):
                    seed = next(seeds)
                    report['feasibility_starts'] += 1
                    candidate = attempt(seed, 0., 0.)
                    if candidate is not None:
                        # Searching a new start can return the identical
                        # incumbent. Retain it once, while continuing coverage;
                        # duplicate bookkeeping must not consume refinement time.
                        z = candidate['z']
                        key = tuple(np.r_[z[:3], np.outer(z[3:7], z[3:7]).ravel(), z[7:]])
                        if key not in primary_keys:
                            primary.append(candidate)
                            primary_keys.add(key)
                        if candidate['posture'] <= .1*self.posture_tolerance:
                            break  # The source posture has the global lower bound zero.
                if not primary:
                    report['elapsed_seconds'] = time.monotonic()-started
                    report['search_termination'] = 'budget_exhausted'
                    raise RuntimeError('No converged, in-bounds posture endpoint meets task constraints')
                best, cap, candidates = np.inf, np.inf, []

                def retain(candidate):
                    nonlocal best, cap, candidates
                    best = min(best, candidate['posture'])
                    cap = self.posture_tolerance if best <= self.posture_tolerance else best+self.posture_tolerance
                    candidates = [c for c in candidates if c['posture'] <= cap+1e-8]
                    if candidate['posture'] > cap+1e-8:
                        return False
                    candidates.append(candidate)
                    return True

                for candidate in primary:
                    retain(candidate)
                # Keep the best valid primary point if motion refinement cannot
                # finish; never sacrifice its posture to a cheaper displacement.
                for candidate in sorted(candidates.copy(),key=lambda c:c['motion']):
                    refined = attempt(candidate['z'], 1., cap)
                    if refined is not None:
                        retain(refined)
                # Zero posture certifies only the primary objective. Additional
                # starts use the same kernel and fixed anchor, interleaving pose
                # feasibility with movement refinement while retaining incumbents.
                extra_index = 0
                while time.monotonic() < deadline:
                    if extra_index >= branch_limit-1 and (candidate_filter is None or any(admitted(c) for c in candidates)):
                        break
                    seed = next(seeds)
                    extra_index += 1
                    candidate = attempt(seed, 0., 0.)
                    if candidate is None:
                        continue
                    if not retain(candidate):
                        continue
                    refined = attempt(candidate['z'], 1., cap)
                    if refined is not None:
                        retain(refined)
                candidates = [c for c in candidates if admitted(c)]
                if not candidates:
                    raise RuntimeError('No endpoint passes the captured collision/static-effort checks')
                chosen = min(candidates,key=lambda c:c['motion'])
                report.update(status='posture_then_motion', posture_cap=cap,
                    motion_refinement_succeeded=any(d['phase']=='motion' and d['accepted_candidate'] for d in details))
        report.update(valid_candidates=len(candidates), elapsed_seconds=time.monotonic()-started,
            objective=chosen['motion'], posture=chosen['posture'], motion=chosen['motion'],
            posture_lower_bound_within_tolerance=chosen['posture'] <= self.posture_tolerance+1e-8,
            position_error_m=chosen['position_error_m'], orientation_error_rad=chosen['orientation_error_rad'],
            tool_pose_world_xyz_quat_wxyz=chosen['tool_pose_world_xyz_quat_wxyz'])
        # Keep distinct validated endpoints for downstream collision/effort
        # filtering. Quaternion signs describe the same physical attitude.
        distinct = []
        for candidate in sorted(candidates, key=lambda c:c['motion']):
            if any(np.max(np.abs(candidate['z'][:3]-other['z'][:3])) < 1e-6
                   and np.max(np.abs(candidate['joints']-other['joints'])) < 1e-6
                   and (Rotation.from_quat(candidate['z'][[4,5,6,3]]).inv()
                        * Rotation.from_quat(other['z'][[4,5,6,3]])).magnitude() < 1e-6
                   for other in distinct):
                continue
            distinct.append(candidate)
        report.update(selected_candidate_id=chosen['candidate_id'], distinct_candidates=len(distinct),
            search_termination='budget_exhausted' if time.monotonic() >= deadline else 'configured_starts_complete',
            candidates=[dict(candidate_id=c['candidate_id'], configuration=c['z'].tolist(),
                             posture=c['posture'], motion=c['motion']) for c in distinct])
        if return_all:
            return [(c['pose'],c['joints'],c['motion']) for c in distinct]
        return chosen['pose'], chosen['joints']
