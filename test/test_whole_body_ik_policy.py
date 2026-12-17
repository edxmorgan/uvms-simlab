"""The shared endpoint policy must not freeze tracking errors or mutable defaults."""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from simlab.controller_profiles import ARM_DEFAULTS
from simlab.motion_planning.whole_body import whole_body_defaults, endpoint_policy_settings
from simlab.motion_planning.kinematics.inverse.whole_body import EndpointIK

ROOT = Path(__file__).resolve().parents[1]/'resource'


def test_shared_profile_returns_owned_values_and_applies_live_velocity_caps():
    first = whole_body_defaults(ROOT)
    expected = first['velocity_limits'][0]
    first['velocity_limits'][0] = 99.
    assert whole_body_defaults(ROOT)['velocity_limits'][0] == expected
    settings = endpoint_policy_settings(ROOT, joint_velocity=[.2,.3,.1,.4])
    np.testing.assert_allclose(settings['motion_scales'][3:7], [.2,.3,.1,.36])
    assert settings['max_vehicle_tilt'] == whole_body_defaults(ROOT)['max_vehicle_tilt']-.01


def test_strict_optimality_certificate_does_not_freeze_small_actual_tracking_error():
    solver = EndpointIK(ROOT)
    world = np.array([0.,0.,-2.,0.,0.,0.])
    joints = np.array([3.1,.7,.4,2.1])
    goal = np.asarray(solver.fk(joints, ARM_DEFAULTS.base_T0_new, world, ARM_DEFAULTS.tipOffset)[-1]).ravel()
    rotation = Rotation.from_quat(goal[[4,5,6,3]]).as_matrix()
    args = dict(target_position=goal[:3], target_rotation=rotation, base=ARM_DEFAULTS.base_T0_new,
                tip=ARM_DEFAULTS.tipOffset, lower=[1.,.01,.01,.01], upper=[5.5,3.4,3.4,5.7])
    measured = world.copy(); measured[0] += .003  # Within broad arrival tolerance, not exact IK feasibility.
    pose, arm = solver.solve(joints, measured, **args)
    assert solver.last_report['status'] != 'already_optimal_within_tolerance'
    actual = np.asarray(solver.fk(arm, ARM_DEFAULTS.base_T0_new, pose, ARM_DEFAULTS.tipOffset)[-1]).ravel()
    assert np.linalg.norm(actual[:3]-goal[:3]) < 1e-6
    assert solver.last_report['motion'] > 0


def test_nonzero_posture_optimum_remains_feasible_in_primary_phase():
    solver = EndpointIK(ROOT)
    world = np.array([0.,0.,-2.,0.,0.,0.]); joints = np.array([1.5,.7,.4,2.1])
    tool = np.asarray(solver.fk(joints, ARM_DEFAULTS.base_T0_new, world, ARM_DEFAULTS.tipOffset)[-1]).ravel()
    pose, arm = solver.solve(joints, world, tool[:3], Rotation.from_quat(tool[[4,5,6,3]]).as_matrix(),
        ARM_DEFAULTS.base_T0_new, ARM_DEFAULTS.tipOffset, [1.5,.6,.3,2.], [1.51,.8,.5,2.2],
        base_align_weight=1.)
    assert solver.last_report['posture'] >= 1+np.cos(1.51)-1e-6
    assert solver.last_report['posture'] <= solver.last_report['posture_cap']+1e-8
    assert solver.last_report['position_error_m'] < 1e-6
    assert solver.last_report['orientation_error_rad'] < 1e-6


def test_motion_refinement_cannot_discard_newly_discovered_better_posture():
    # Deliberately conflicting candidate scores exercise priority bookkeeping,
    # independently of convergence luck in a particular nonlinear solver.
    selector = EndpointIK(ROOT)
    first = np.r_[[0.,0.,0.,1.,0.,0.,0.], [3.1,.7,.4,2.1]]
    better = first.copy(); better[0] = 1.

    class Kernel:
        def __call__(self, *, p, **kwargs):
            z = first if p[-2] == 0 else better
            return dict(x=z, f=1.)
        def stats(self):
            return dict(success=True, return_status='Solve_Succeeded', iter_count=1)

    def score(z, p):
        key = round(float(z[0]))
        return ({0:1.,1:0.,2:2.} if p[-2] == 0 else {0:.1,1:1.,2:0.})[key]

    selector.solver = Kernel()
    selector.objective = score
    selector.constraints = lambda z, p: np.zeros(11)
    selector.fk = lambda *args: [np.array([0.,0.,0.,1.,0.,0.,0.])]
    pose, _ = selector.solve([3.1,.7,.4,2.1], [2.,0.,0.,0.,0.,0.], [0.,0.,0.], np.eye(3),
        ARM_DEFAULTS.base_T0_new, ARM_DEFAULTS.tipOffset, [1.,.01,.01,.01], [5.5,3.4,3.4,5.7])
    assert pose[0] == 1.  # Better posture wins even though its motion score is larger.
    assert selector.last_report['posture'] == 0.
    assert selector.last_report['posture_cap'] == selector.posture_tolerance


def test_bounded_branch_search_recovers_cheaper_exact_task_configuration():
    # Reproduced counterexample: one locally successful refinement costs ~870;
    # another arm/wrist branch reaches the identical tool pose below 800.
    solver = EndpointIK(ROOT)
    world = [.3509325044953554,.12130181084603586,-2.9666701111217813,
             -.04732668902527589,.04627293313946983,.9923287619621091]
    q = [1.4659873728621138,1.4655201371584132,2.1660783914735475,2.8065597729468097]
    goal = np.array([.07159184401370727,-.6513718770984679,-1.7096287598225035,
                     .4239585186074186,.29612169456164883,.8559027633267402,-.0012554838871411391])
    pose, arm = solver.solve(q, world, goal[:3], Rotation.from_quat(goal[[4,5,6,3]]).as_matrix(),
        ARM_DEFAULTS.base_T0_new, ARM_DEFAULTS.tipOffset, [1.,.01,.01,.01], [5.5,3.4,3.4,5.7],
        vehicle_bounds=[[-22.896019592285157,22.88589385986328],
                        [-14.744254150390626,14.744287719726563],[-7.99,-.01]],
        base_align_weight=1., time_budget=1., branch_limit=4)
    assert solver.last_report['motion'] < 800.
    assert solver.last_report['posture'] <= solver.posture_tolerance+1e-8
    tool = np.asarray(solver.fk(arm, ARM_DEFAULTS.base_T0_new, pose, ARM_DEFAULTS.tipOffset)[-1]).ravel()
    assert np.linalg.norm(tool[:3]-goal[:3]) < 1e-6
    assert (Rotation.from_quat(goal[[4,5,6,3]]).inv()*Rotation.from_quat(tool[[4,5,6,3]])).magnitude() < 1e-6


def test_feasibility_search_uses_remaining_budget_after_former_finite_seed_prefix():
    # A finite sequence ending before its budget is exhausted must not be
    # confused with infeasibility. Exercise orchestration independently from
    # a particular local optimizer's convergence basin.
    selector = EndpointIK(ROOT)
    solution = np.r_[[0., 0., -2., 1., 0., 0., 0.], [3.1, .7, .4, 2.1]]
    starts = []
    class Kernel:
        def __call__(self, *, x0, p, **kwargs):
            if p[-2] == 0.:
                starts.append(np.array(x0)[7:].copy())
            self.success = len(starts) > 12
            return dict(x=solution, f=1.)
        def stats(self):
            return dict(success=self.success, return_status='Solve_Succeeded' if self.success
                        else 'Infeasible_Problem_Detected', iter_count=1)
    selector.solver = Kernel()
    selector.objective = lambda z, p: float(p[-2])
    selector.constraints = lambda z, p: np.r_[z[:3]-[0., 0., -2.], np.zeros(8)]
    selector.fk = lambda *args: [np.array([0., 0., -2., 1., 0., 0., 0.])]
    pose, _ = selector.solve([3.1, .7, .4, 2.1], [1., 0., -2., 0., 0., 0.],
        [0., 0., -2.], np.eye(3), ARM_DEFAULTS.base_T0_new, ARM_DEFAULTS.tipOffset,
        [1., .01, .01, .01], [5.5, 3.4, 3.4, 5.7], branch_limit=1)
    np.testing.assert_array_equal(pose[:3], [0., 0., -2.])
    assert len(starts) == 13 and len({tuple(q) for q in starts}) == 13
    assert selector.last_report['feasibility_starts'] == 13


def test_heading18_feasible_branch_is_found_with_unchanged_budget_and_constraints():
    solver = EndpointIK(ROOT)
    world = [-.012161744176045874, -.037929386216611904, -1.47946406216737,
             .06206376102776455, -.04569043303230421, -2.1843906882992234]
    q = [4.643065016612285, 1.5526994525867306, 1.5820150244848308, 1.5423001622102224]
    goal = np.array([-.7195364828835282, .1775925663900756, -2.033531860619099,
                    .9532289628572638, -.1784493134641112, -.15904214585782425, .18497562740856227])
    rotation = Rotation.from_quat(goal[[4, 5, 6, 3]])
    pose, arm = solver.solve(q, world, goal[:3], rotation.as_matrix(),
        ARM_DEFAULTS.base_T0_new, ARM_DEFAULTS.tipOffset, [1., .01, .01, .01], [5.5, 3.4, 3.4, 5.7],
        vehicle_bounds=[[-22.896019592285157, 22.88589385986328],
                        [-14.744254150390626, 14.744287719726563], [-7.99, -.01]],
        base_align_weight=1., vehicle_heading=rotation.as_matrix()[:, 2],
        time_budget=.2, branch_limit=4)
    tool = np.asarray(solver.fk(arm, ARM_DEFAULTS.base_T0_new, pose, ARM_DEFAULTS.tipOffset)[-1]).ravel()
    assert np.linalg.norm(tool[:3]-goal[:3]) < 1e-6
    assert (rotation.inv()*Rotation.from_quat(tool[[4, 5, 6, 3]])).magnitude() < 1e-6
    assert solver.last_report['posture'] <= solver.posture_tolerance+1e-8
    assert solver.last_report['motion'] <= 377.9605056215159*(1.+1e-6)
