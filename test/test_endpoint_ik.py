from pathlib import Path
import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R
from simlab.motion_planning.kinematics.inverse.whole_body import EndpointIK
from simlab.controller_profiles import ARM_DEFAULTS as P

ROOT=Path(__file__).resolve().parents[1]/'resource'



def test_alignment_toggle_preserves_tool_pose_and_changes_posture():
    solver=EndpointIK(ROOT)
    q=[1.5,.7,.4,2.1];world=[0,0,-2,0,0,0]
    initial=np.array(solver.fk(q,P.base_T0_new,world,P.tipOffset)[-1]).ravel()
    target=R.from_quat(initial[[4,5,6,3]])
    errors=[]
    for weight in (0.,1.):
        x,j=solver.solve(q,world,initial[:3],target.as_matrix(),P.base_T0_new,
            P.tipOffset,[.01]*4,[6.27,3.4,3.4,5.7],base_align_weight=weight)
        first=np.array(solver.fk(j,P.base_T0_new,np.zeros(6),P.tipOffset)[0]).ravel()
        errors.append(np.arccos(np.clip(-R.from_quat(first[[4,5,6,3]]).as_matrix()[0,0],-1,1)))
        assert solver.last_report['position_error_m']<1e-6
        assert solver.last_report['orientation_error_rad']<1e-6
    assert errors[0]>np.radians(80)
    assert errors[1]<np.radians(10)



class Solver:
    def __init__(self, candidates):
        self.fallback = candidates[-1]
        self.candidates = iter(candidates)

    def __call__(self, **kwargs):
        self.current = next(self.candidates, self.fallback)
        return {'x': self.current[0], 'f': self.current[1]}

    def stats(self):
        return {'success': True, 'return_status': 'Solve_Succeeded'}


def candidate(joints=.5, position=0., cost=1.):
    return (np.r_[[position,0.,0.], [1.,0.,0.,0.], np.full(4,joints)], cost)


def solve(candidates):
    def fk(q, base, world, tip):
        return [np.r_[world[:3], [1.,0.,0.,0.]]]
    policy = EndpointIK(ROOT)
    policy.solver = Solver(candidates)
    # Deliberately make the source residuals appear feasible while preventing
    # the already-optimal fast path. The adapter must still enforce its own
    # quaternion, joint-bound and independent FK checks on solver output.
    policy.constraints = lambda z, p: np.r_[np.zeros(7),1.,0.,1.,1.]
    policy.objective = lambda z, p: 1.
    policy.fk = fk
    result = policy.solve(np.full(4,.5), np.zeros(6), np.zeros(3), np.eye(3),
                          np.zeros(6), np.zeros(6), np.zeros(4), np.ones(4))
    return policy, result


def test_solver_success_cannot_override_joint_limit_rejection():
    with pytest.raises(RuntimeError):
        solve([candidate(joints=2., cost=-10.)])



def test_bounded_arm_ik_uses_forward_model_and_preserves_stationary_posture():
    from simlab.motion_planning.kinematics.inverse.arm import ManipulatorPositionIK
    from simlab.motion_planning.kinematics.inverse.base import ManipulatorIKRequest
    solver = ManipulatorPositionIK(ROOT)
    lower = np.array([1., .01, .01, .01]); upper = np.array([5.5, 3.4, 3.4, 5.7])
    rng = np.random.default_rng(17)
    for _ in range(30):
        q = rng.uniform(lower+.15, upper-.15)
        goal_q = np.clip(q+rng.uniform(-.08, .08, 4), lower+.1, upper-.1)
        target = np.asarray(solver.fk(goal_q, np.zeros(6), np.zeros(6), P.tipOffset)[-1]).ravel()[:3]
        result = solver.solve_request(ManipulatorIKRequest(target, q, lower, upper, P.tipOffset))
        assert result.success, result.message
        actual = np.asarray(solver.fk(result.joints, np.zeros(6), np.zeros(6), P.tipOffset)[-1]).ravel()[:3]
        assert np.linalg.norm(actual-target) < .001
        assert np.all(np.asarray(result.joints)>=lower) and np.all(np.asarray(result.joints)<=upper)
        same = solver.solve_request(ManipulatorIKRequest(actual, result.joints, lower, upper, P.tipOffset))
        np.testing.assert_allclose(same.joints, result.joints, atol=1e-5)



def test_stale_feedback_blocks_arm_ik_before_solver():
    from types import SimpleNamespace
    from unittest.mock import Mock
    from simlab.robot import Robot
    robot = SimpleNamespace(execution_gate=SimpleNamespace(ready=lambda: False),
                            manipulator_ik=Mock(), node=SimpleNamespace(get_logger=lambda: Mock()))
    with pytest.raises(ValueError, match="fresh feedback"):
        Robot.manipulator_inverse_kinematics(robot, [.2, 0., -.4])
    Robot.solve_inverse_kinematics_wrt_world_frame(robot, None)
    robot.manipulator_ik.solve_request.assert_not_called()
