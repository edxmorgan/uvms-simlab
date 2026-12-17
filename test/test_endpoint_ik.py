from pathlib import Path
import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R
from simlab.motion_planning.kinematics.inverse.whole_body import EndpointIK
from simlab.controller_profiles import ARM_DEFAULTS as P
from simlab.motion_planning.kinematics.inverse.base import IKCapability

ROOT=Path(__file__).resolve().parents[1]/'resource'


def test_ik_registry_enforces_capability():
    from simlab.motion_planning.kinematics.inverse import ik_class, ManipulatorPositionIK
    from simlab.motion_planning.kinematics.inverse.base import WholeBodyIKTemplate, ManipulatorIKTemplate
    assert ik_class('whole_body_endpoint', capability=IKCapability.WHOLE_BODY_POSE) is EndpointIK
    assert issubclass(EndpointIK, WholeBodyIKTemplate)
    assert ik_class('manipulator_position', capability=IKCapability.MANIPULATOR_POSITION) is ManipulatorPositionIK
    assert issubclass(ManipulatorPositionIK, ManipulatorIKTemplate)
    with pytest.raises(ValueError):
        ik_class('manipulator_position', capability=IKCapability.WHOLE_BODY_POSE)
    with pytest.raises(KeyError):
        ik_class('missing', capability=IKCapability.WHOLE_BODY_POSE)
    with pytest.raises(TypeError, match='capability must be IKCapability'):
        ik_class('whole_body_endpoint', capability='pose')



def test_manipulator_solver_is_selected_per_robot():
    from simlab.robot import Robot
    from types import SimpleNamespace
    from unittest.mock import Mock
    first = SimpleNamespace(get_state=lambda: {"q": [1., 2., 3., 4.]}, manipulator_ik=Mock(), ik_joint_lower=np.zeros(4), ik_joint_upper=np.full(4, 6.))
    second = SimpleNamespace(manipulator_ik=Mock())
    from simlab.motion_planning.kinematics.inverse.base import IKResult, IKStatus
    first.manipulator_ik.solve_request.return_value = IKResult(IKStatus.SUCCESS, joints=(1., 2., 3., 4.))
    assert Robot.manipulator_inverse_kinematics(first, [.1, .2, .3]) == [1., 2., 3., 4.]
    assert first.manipulator_ik.solve_request.call_args.args[0].target_position == [.1, .2, .3]
    second.manipulator_ik.solve_request.assert_not_called()


@pytest.mark.parametrize('joints', [(2.4, .97, .55, 0.), (2.4, .97, .55, 5.8),
                                  (float('nan'), .97, .55, 2.), (2.4, .97, .55)])
def test_arm_command_rejects_invalid_actuator_endpoint(joints):
    from simlab.robot import Robot
    from types import SimpleNamespace
    from unittest.mock import Mock
    from simlab.motion_planning.kinematics.inverse.base import IKResult, IKStatus
    robot = SimpleNamespace(get_state=lambda: {"q": [2.4, .97, .55, 2.]}, manipulator_ik=Mock(),
                            ik_joint_lower=np.array([1., .01, .01, .01]),
                            ik_joint_upper=np.array([5.5, 3.4, 3.4, 5.7]))
    robot.manipulator_ik.solve_request.return_value = IKResult(IKStatus.SUCCESS, joints=joints)
    with pytest.raises(ValueError, match='outside actuator limits'):
        Robot.manipulator_inverse_kinematics(robot, [.2, 0., -.4])

@pytest.mark.parametrize('angle',[0.,90.,179.9,180.])
def test_known_feasible_full_pose_with_large_wrist_rotations(angle):
    solver=EndpointIK(ROOT)
    q=np.array([3.1,.7,.4,2.1]);world=np.array([0.,0.,-2.,0.,0.,0.])
    initial=np.array(solver.fk(q,P.base_T0_new,world,P.tipOffset)[-1]).ravel()
    witness = q.copy(); witness[3] += np.radians(angle)
    witness_pose = np.asarray(solver.fk(witness,P.base_T0_new,world,P.tipOffset)[-1]).ravel()
    target = R.from_quat(witness_pose[[4,5,6,3]])
    assert (R.from_quat(initial[[4,5,6,3]]).inv()*target).magnitude() == pytest.approx(np.radians(angle))
    x,j=solver.solve(q,world,initial[:3],target.as_matrix(),P.base_T0_new,P.tipOffset,[.01]*4,[6.27,3.4,3.4,5.7])
    final=np.array(solver.fk(j,P.base_T0_new,x,P.tipOffset)[-1]).ravel()
    assert np.linalg.norm(final[:3]-initial[:3])<.01
    assert (target.inv()*R.from_quat(final[[4,5,6,3]])).magnitude()<.05
    assert np.all(j>=.01-1e-9) and np.all(j<=np.array([6.27,3.4,3.4,5.7])+1e-9)
    assert solver.last_report['attempts'] or solver.last_report.get('status') == 'already_optimal_within_tolerance'


def test_nonfinite_start_is_rejected():
    solver=EndpointIK(ROOT)
    with pytest.raises(ValueError):
        solver.solve([3.1,.7,.4,float("nan")],np.zeros(6),np.zeros(3),np.eye(3),P.base_T0_new,P.tipOffset,[.01]*4,[6.27,3.4,3.4,5.7])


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


def test_primary_alignment_objective_matches_fk_and_is_separate_from_movement():
    solver = EndpointIK(ROOT)
    objective = solver.solver.get_function('nlp_f')
    for angle in (.01, 1.5, np.pi, 6.27):
        for mount in (P.base_T0_new, [.19,0,-.12,.3,-.4,.7]):
            z = np.r_[[0,0,-2,1,0,0,0],[angle,.7,.4,2.1]]
            # Canonical source schema: measured11, goal7, mount6, tip6,
            # alignment, tilt, scales8, weights4, heading3, phase, posture cap.
            p = np.r_[z,[0,0,-2,1,0,0,0],mount,P.tipOffset,0.,np.deg2rad(10)-.01,
                      [.15]*3,[.3]*4,.2,[4.,1.,4.,1.],0.,1.,0.,0.,1e6]
            assert len(p) == 49
            off = float(objective(z,p)); p[30] = 1.
            on = float(objective(z,p))
            first = np.asarray(solver.fk(z[7:],mount,np.zeros(6),P.tipOffset)[0]).ravel()
            expected = 1+R.from_quat(first[[4,5,6,3]]).as_matrix()[0,0]
            assert on-off == pytest.approx(expected,abs=1e-10)
            p[47] = 1.
            movement_on = float(objective(z,p)); p[30] = 0.
            assert float(objective(z,p)) == pytest.approx(movement_on,abs=1e-10)


@pytest.mark.parametrize('axis', np.eye(3))
def test_axis_target_is_proper_rotation_without_parallel_axis_singularity(axis):
    from simlab.motion_planning.kinematics.inverse.whole_body import aligned_target_rotation
    marker=R.from_euler('xyz',[.2,-.4,.8]).as_matrix()
    target=aligned_target_rotation(marker,axis)
    np.testing.assert_allclose(target.T@target,np.eye(3),atol=1e-12)
    assert np.linalg.det(target)==pytest.approx(1.)
    np.testing.assert_allclose(target[:,2],marker@axis,atol=1e-12)
    if axis[2]==1:
        np.testing.assert_allclose(target,marker,atol=1e-12)


def test_typed_ik_rejects_wrong_request_without_invoking_solver():
    from simlab.motion_planning.kinematics.inverse import ik_class
    from simlab.motion_planning.kinematics.inverse.base import ManipulatorIKRequest, IKStatus
    solver = ik_class('whole_body_endpoint', capability=IKCapability.WHOLE_BODY_POSE)(ROOT)
    result = solver.solve_request(ManipulatorIKRequest([0., 0., 0.], [3.1,.7,.4,2.1], [1.,.01,.01,.01], [5.5,3.4,3.4,5.7], P.tipOffset))
    assert result.status is IKStatus.INVALID_INPUT
    assert result.joints is None and result.vehicle_pose is None


@pytest.mark.parametrize('target', [[float('nan'), 0., 0.], [0., 0.], [float('inf'), 0., 0.]])
def test_typed_arm_ik_rejects_invalid_targets(target):
    from simlab.motion_planning.kinematics.inverse import ManipulatorPositionIK
    from simlab.motion_planning.kinematics.inverse.base import ManipulatorIKRequest, IKStatus
    result = ManipulatorPositionIK(ROOT).solve_request(ManipulatorIKRequest(target, [3.1,.7,.4,2.1], [1.,.01,.01,.01], [5.5,3.4,3.4,5.7], P.tipOffset))
    assert result.status is IKStatus.INVALID_INPUT
    assert result.joints is None


def test_arm_result_guarantees_are_per_request():
    from simlab.motion_planning.kinematics.inverse import ManipulatorPositionIK
    from simlab.motion_planning.kinematics.inverse.base import ManipulatorIKRequest
    solver = ManipulatorPositionIK(ROOT)
    q = [3.1, .7, .4, 2.1]
    target = np.asarray(solver.fk(q, np.zeros(6), np.zeros(6), P.tipOffset)[-1]).ravel()[:3]
    request = ManipulatorIKRequest(target, q, [1.,.01,.01,.01], [5.5,3.4,3.4,5.7], P.tipOffset)
    result = solver.solve_request(request)
    assert result.success and result.vehicle_pose is None
    assert result.guarantees == frozenset({'finite_solution', 'joint_limits', 'position_endpoint'})
    solver.position = lambda *args: (_ for _ in ()).throw(RuntimeError('failed'))
    failed = solver.solve_request(request)
    assert not failed.success and failed.joints is None and not failed.guarantees
    assert result.success


def test_typed_whole_body_validates_rotation_and_nonfinite_fk():
    from dataclasses import replace
    from simlab.motion_planning.kinematics.inverse.base import WholeBodyIKRequest, IKStatus, validate_pose_endpoint
    solver = EndpointIK(ROOT)
    q = np.array([3.1, .7, .4, 2.1]); world = np.array([0., 0., -2., 0., 0., 0.])
    actual = np.array(solver.fk(q, P.base_T0_new, world, P.tipOffset)[-1]).ravel()
    request = WholeBodyIKRequest(q, world, actual[:3], R.from_quat(actual[[4,5,6,3]]).as_matrix(),
                                P.base_T0_new, P.tipOffset, [.01]*4, [6.27,3.4,3.4,5.7])
    good = solver.solve_request(request)
    assert good.success and 'endpoint_pose' in good.guarantees
    assert good.diagnostics['position_error_m'] < .01
    for bad in (replace(request, target_rotation=np.zeros((3,3))),
                replace(request, target_rotation=np.diag([1.,1.,-1.])),
                replace(request, position_tolerance=float('nan'))):
        rejected = solver.solve_request(bad)
        assert rejected.status is IKStatus.INVALID_INPUT and rejected.joints is None
    with pytest.raises(ValueError, match='FK pose'):
        validate_pose_endpoint(request, world, q, lambda *args: [np.full(7, np.nan)])


def test_duplicate_registry_names_are_rejected(monkeypatch):
    import simlab.motion_planning.kinematics.inverse as registry
    monkeypatch.setattr(registry, 'DEFAULT_IK_CLASSES', [EndpointIK, EndpointIK])
    with pytest.raises(ValueError, match='Duplicate'):
        registry.ik_class('whole_body_endpoint', capability=IKCapability.WHOLE_BODY_POSE)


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


def test_solver_success_cannot_override_fk_endpoint_rejection():
    with pytest.raises(RuntimeError):
        solve([candidate(position=1.)]*4)


def test_solver_success_cannot_override_invalid_quaternion():
    z, cost = candidate()
    z[3:7] = 0.
    with pytest.raises(RuntimeError):
        solve([(z,cost)]*4)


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


def test_bounded_arm_ik_rejects_unreachable_and_invalid_start():
    from simlab.motion_planning.kinematics.inverse.arm import ManipulatorPositionIK
    from simlab.motion_planning.kinematics.inverse.base import ManipulatorIKRequest
    solver = ManipulatorPositionIK(ROOT)
    for q, target in (([3., .7, .4, 2.], [10., 0., 0.]), ([3., .7, .4, float("nan")], [.2, 0., -.4])):
        result = solver.solve_request(ManipulatorIKRequest(target, q, [1., .01, .01, .01], [5.5, 3.4, 3.4, 5.7], P.tipOffset))
        assert not result.success and result.joints is None


@pytest.mark.parametrize("joint,bound", [(1, "lower"), (3, "upper")])
def test_measured_limit_crossing_can_request_bounded_arm_endpoint(joint, bound):
    from simlab.motion_planning.kinematics.inverse.arm import ManipulatorPositionIK
    from simlab.motion_planning.kinematics.inverse.base import ManipulatorIKRequest
    solver = ManipulatorPositionIK(ROOT)
    lower = np.array([1., .01, .01, .01])
    upper = np.array([5.5, 3.4, 3.4, 5.7])
    q = np.array([3.1, .7, .4, 2.1])
    q[joint] = lower[joint] - .002 if bound == "lower" else upper[joint] + .002
    original = q.copy()
    target_q = np.clip(q, lower + .03, upper - .03)
    target = np.asarray(solver.fk(target_q, np.zeros(6), np.zeros(6), P.tipOffset)[-1]).ravel()[:3]
    result = solver.solve_request(ManipulatorIKRequest(target, q, lower, upper, P.tipOffset))
    assert result.success, result.message
    assert np.all(np.asarray(result.joints) >= lower)
    assert np.all(np.asarray(result.joints) <= upper)
    np.testing.assert_array_equal(q, original)


def test_whole_body_recovers_logged_shoulder_boundary_without_changing_measurement():
    from simlab.motion_planning.kinematics.inverse.base import WholeBodyIKRequest
    solver = EndpointIK(ROOT)
    q = np.array([3.1433, .00815, 1.2355, 2.2163])
    original = q.copy()
    world = np.array([0., 0., -2., 0., 0., 0.])
    target_q = q.copy(); target_q[1] = .05
    pose = np.asarray(solver.fk(target_q, P.base_T0_new, world, P.tipOffset)[-1]).ravel()
    lower = np.array([1., .01, .01, .01]); upper = np.array([5.5, 3.4, 3.4, 5.7])
    request = WholeBodyIKRequest(q, world, pose[:3], R.from_quat(pose[[4,5,6,3]]).as_matrix(),
                                P.base_T0_new, P.tipOffset, lower, upper)
    result = solver.solve_request(request)
    assert result.success, result.message
    assert np.all(np.asarray(result.joints) >= lower - 1e-9)
    assert np.all(np.asarray(result.joints) <= upper + 1e-9)
    np.testing.assert_array_equal(q, original)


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


def test_launch_surface_target_respects_vehicle_bounds():
    from simlab.motion_planning.kinematics.inverse.base import WholeBodyIKRequest
    solver = EndpointIK(ROOT)
    bounds = np.array([[-22.896, 22.886], [-14.744, 14.744], [-7.99, -.01]])
    request = WholeBodyIKRequest(
        [3.143642187, 1.602542639, 2.525663614, 3.611781836],
        [-2.3461732255, -2.5980310929, 0., 0., 0., 2.0906],
        [-2.629632977, -1.866612911, -.220351714],
        R.from_quat([1., 0., 0., 0.]).as_matrix(), P.base_T0_new, P.tipOffset,
        [1., .01, .01, .01], [5.5, 3.4, 3.4, 5.7], vehicle_bounds=bounds)
    result = solver.solve_request(request)
    assert result.success, result.message
    xyz = np.asarray(result.vehicle_pose)[:3]
    assert np.all(xyz >= bounds[:, 0]-1e-9)
    assert np.all(xyz <= bounds[:, 1]+1e-9)
    assert result.diagnostics['position_error_m'] < 1e-6


def test_invalid_vehicle_bounds_rejected():
    solver = EndpointIK(ROOT)
    with pytest.raises(ValueError, match='Vehicle bounds'):
        solver.solve([3.1,.7,.4,2.1], np.zeros(6), np.zeros(3), np.eye(3),
                     P.base_T0_new, P.tipOffset, [.01]*4, [6.27,3.4,3.4,5.7],
                     vehicle_bounds=[[0,0]]*3)


def test_bounded_position_ik_recovers_known_reachable_local_minima():
    """Targets come from valid FK postures, independently certifying reachability."""
    from simlab.motion_planning.kinematics.inverse.arm import ManipulatorPositionIK
    from simlab.motion_planning.kinematics.inverse.base import ManipulatorIKRequest
    solver = ManipulatorPositionIK(ROOT)
    lower = np.array([1., .01, .01, .01])
    upper = np.array([5.5, 3.4, 3.4, 5.7])
    rng = np.random.default_rng(7401)
    recovered = 0
    for _ in range(150):
        measured, goal = rng.uniform(lower, upper, (2, 4))
        target = np.asarray(solver.fk(goal, np.zeros(6), np.zeros(6), P.tipOffset)[-1]).ravel()[:3]
        result = solver.solve_request(ManipulatorIKRequest(target, measured, lower, upper, P.tipOffset))
        assert result.success, result.message
        recovered += len(result.diagnostics['attempts']) > 1
        actual = np.asarray(solver.fk(result.joints, np.zeros(6), np.zeros(6), P.tipOffset)[-1]).ravel()[:3]
        assert np.linalg.norm(actual-target) <= .001
        assert np.all(np.asarray(result.joints) >= lower)
        assert np.all(np.asarray(result.joints) <= upper)
        assert len(result.diagnostics['attempts']) <= 5
    assert recovered > 0  # The regression actually exercises the fallback.


def test_bounded_position_failure_reports_target_and_solver_without_claiming_unreachability():
    from simlab.motion_planning.kinematics.inverse.arm import ManipulatorPositionIK
    from simlab.motion_planning.kinematics.inverse.base import ManipulatorIKRequest
    solver = ManipulatorPositionIK(ROOT)
    measured = np.array([3.1, .7, .4, 2.1])
    target = [10., 0., 0.]
    result = solver.solve_request(ManipulatorIKRequest(target, measured,
        [1., .01, .01, .01], [5.5, 3.4, 3.4, 5.7], P.tipOffset))
    assert not result.success and result.joints is None
    assert result.diagnostics['target_xyz'] == target
    assert result.diagnostics['measured_joints'] == measured.tolist()
    assert len(result.diagnostics['attempts']) == 5
    assert result.diagnostics['position_error_m'] > .001
    assert 'last_solver_status=' in result.message and 'active_bounds=' in result.message
    assert 'could not validate' in result.message


@pytest.mark.parametrize('heading', [[1., 0., 0.], [-1., 0., 0.], [0., 1., 0.]])
def test_vehicle_heading_is_directed_and_preserves_tool_pose(heading):
    solver = EndpointIK(ROOT)
    q = np.array([3.1, .7, .4, 2.1])
    world = np.array([0., 0., -2., 0., 0., np.pi])
    tool = np.asarray(solver.fk(q, P.base_T0_new, world, P.tipOffset)[-1]).ravel()
    pose, joints = solver.solve(q, world, tool[:3], R.from_quat(tool[[4,5,6,3]]).as_matrix(),
        P.base_T0_new, P.tipOffset, [1., .01, .01, .01], [5.5, 3.4, 3.4, 5.7], vehicle_heading=heading)
    forward = R.from_euler('xyz', pose[3:]).as_matrix()[:2, 0]
    np.testing.assert_allclose(forward/np.linalg.norm(forward), np.array(heading)[:2], atol=1e-5)
    assert solver.last_report['position_error_m'] < 1e-6
    assert solver.last_report['orientation_error_rad'] < 1e-6


def test_vertical_target_axis_does_not_change_free_heading_solution():
    solver = EndpointIK(ROOT)
    args = ([3.1,.7,.4,2.1], [0.,0.,-2.,0.,0.,0.])
    tool = np.asarray(solver.fk(*args[:1], P.base_T0_new, args[1], P.tipOffset)[-1]).ravel()
    kwargs = dict(q=args[0], world_pose=args[1], target_position=tool[:3],
        target_rotation=R.from_quat(tool[[4,5,6,3]]).as_matrix(), base=P.base_T0_new,
        tip=P.tipOffset, lower=[1.,.01,.01,.01], upper=[5.5,3.4,3.4,5.7])
    free_pose, free_joints = solver.solve(**kwargs)
    pose, joints = solver.solve(**kwargs, vehicle_heading=[0.,0.,1.])
    np.testing.assert_allclose(pose, free_pose, atol=1e-8)
    np.testing.assert_allclose(joints, free_joints, atol=1e-8)


@pytest.mark.parametrize('explicit_settings', [False, True])
def test_logged_opposite_facing_pose_can_align_with_target_blue_axis(explicit_settings):
    solver = EndpointIK(ROOT)
    q = [3.13990483065, 1.66248189373, .02126118693, 5.19944359545]
    x = np.array([-.9983374455673171, -.04676269201275966, -.0336985966153499])
    z = np.array([-.03372800705367592, -.00016019017179165127, .9994310360796768])
    attitude = R.from_matrix(np.column_stack((x, np.cross(z, x), z)))
    world = np.r_[[-.153103612599, -.016089648558, -1.084414450243], attitude.as_euler('xyz')]
    rotation = R.from_quat([.682539320686, .015420482802, .730471296598, -.01771917816])
    blue = rotation.apply([0., 0., 1.])
    kwargs = (dict(max_vehicle_tilt=np.deg2rad(10), motion_scales=[.15]*3+[.3]*4+[.2],
                   motion_weights=[4.,1.,4.,1.]) if explicit_settings else {})
    pose, joints = solver.solve(q, world, [-.323202848434, -.024331051856, -1.324624896049],
        rotation.as_matrix(), P.base_T0_new, P.tipOffset,
        [1.,.01,.01,.01], [5.5,3.4,3.4,5.7], vehicle_heading=blue, base_align_weight=1., **kwargs)
    forward = R.from_euler('xyz', pose[3:]).as_matrix()[:2, 0]
    np.testing.assert_allclose(forward/np.linalg.norm(forward), blue[:2]/np.linalg.norm(blue[:2]), atol=1e-5)
    assert solver.last_report['position_error_m'] < 1e-6
    assert solver.last_report['orientation_error_rad'] < 1e-6
    assert R.from_euler('xyz', pose[3:]).as_matrix()[2,2] >= np.cos(np.deg2rad(10))-1e-8


def _logged_task_data(fk, exact_horizontal=False):
    """Recorded failure, with an optional FK-certified horizontal-axis variant."""
    q = np.array([3.1, .7, .4, 2.1])
    world = np.array([-2.4516342946321807,-.4820780440595218,0.,0.,0.,1.0452356998776806])
    xyz = np.array([.30215714342648126,.004667828347871688,-2.0177967211412082])
    rotation = R.from_quat([.988495680092872,.023335273730810284,-.14941395994898846,.0026877518487878316])
    if exact_horizontal:
        # Actual source FK certifies an upright, in-bounds witness. The arm
        # coordinates orient tool +Z horizontally along vehicle forward.
        witness_q = [np.pi,1.6-np.pi/2,1.6,5.24]
        witness = np.asarray(fk(witness_q,P.base_T0_new,[0.,0.,0.,0.,0.,-3.10000349673733],P.tipOffset)[-1]).ravel()
        rotation = R.from_quat(witness[[4,5,6,3]])
        assert abs(rotation.as_matrix()[2,2]) < 1e-10
    bounds = np.array([[-22.896019592285157,22.88589385986328],
                       [-14.744254150390626,14.744287719726563],[-7.99,-.01]])
    return q, world, xyz, rotation, bounds


@pytest.mark.parametrize('exact_horizontal', [False, True], ids=['logged_goal','horizontal_axis'])
def test_upright_posture_is_selected_on_first_execution_and_does_not_walk_on_reexecution(exact_horizontal):
    from simlab.motion_planning.whole_body import vehicle_tilt
    solver = EndpointIK(ROOT)
    q, world, xyz, rotation, bounds = _logged_task_data(solver.fk, exact_horizontal)
    previous = None
    for _ in range(3):
        pose, joints = solver.solve(q,world,xyz,rotation.as_matrix(),P.base_T0_new,P.tipOffset,
            [1.,.01,.01,.01],[5.5,3.4,3.4,5.7],vehicle_bounds=bounds,
            vehicle_heading=rotation.as_matrix()[:,2],base_align_weight=1.)
        quaternion = R.from_euler('xyz',pose[3:]).as_quat()[[3,0,1,2]]
        assert np.degrees(vehicle_tilt(quaternion)) < .1
        actual = np.asarray(solver.fk(joints,P.base_T0_new,pose,P.tipOffset)[-1]).ravel()
        np.testing.assert_allclose(actual[:3],xyz,atol=1e-6)
        assert (R.from_quat(actual[[4,5,6,3]]).inv()*rotation).magnitude() < 1e-5
        assert np.all(joints >= np.array([1.,.01,.01,.01])-1e-9)
        assert np.all(joints <= np.array([5.5,3.4,3.4,5.7])+1e-9)
        if previous is not None:
            assert np.linalg.norm(pose[:3]-previous[0][:3]) < .001
            assert (R.from_euler('xyz',pose[3:]).inv()*R.from_euler('xyz',previous[0][3:])).magnitude() < .001
            assert np.max(np.abs(joints-previous[1])) < .003
        previous = (pose.copy(),joints.copy())
        # Perfect tracking isolates optimizer behavior from any PID/plant error.
        world, q = pose, joints
