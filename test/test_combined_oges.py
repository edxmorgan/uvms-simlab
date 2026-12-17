"""One coherent SimLab tick reaches the composed source controller exactly once."""
from unittest.mock import Mock
import numpy as np
import pytest

pytest.importorskip('namor')
from simlab.controllers.base import paired_control
from independent_oges import IndependentController, IndependentAwareController
from simlab.controllers.oges_combined import (OgesCombinedController, OgesCombinedMeanController,
    OgesCombinedIpoptController, OgesCombinedMeanIpoptController,
    OgesCombinedAwareController, OgesCombinedAwareIpoptController)
from test_oges_disturbance_modes import snapshot


@pytest.fixture(scope='module')
def controllers():
    node = Mock(); node.get_parameter.return_value.value = ''
    return [cls(node, 4, 'robot_1_') for cls in
            (IndependentController, OgesCombinedController, OgesCombinedMeanController)]


def inputs(seed=102):
    rng = np.random.default_rng(seed)
    state = np.r_[[0., 0., 2., .1, -.08, .2], rng.normal(0., .01, 6)]
    q = np.r_[[3.1, .7, .4, 2.1], .01]
    return dict(vehicle=dict(state=state, target_pos=state[:6]+rng.normal(0., .02, 6),
                target_vel=rng.normal(0., .01, 6), target_acc=rng.normal(0., .005, 6)),
        arm=dict(q=q, q_dot=rng.normal(0., .005, 5), q_ref=q+rng.normal(0., .01, 5),
                 dq_ref=rng.normal(0., .005, 5), ddq_ref=rng.normal(0., .002, 5)), dt=.01)


def evaluate(controller, args, **kwargs):
    return paired_control(controller.vehicle_controller, controller.arm_controller, **args, **kwargs)


@pytest.fixture(scope='module')
def aware_controllers():
    node = Mock(); node.get_parameter.return_value.value = ''
    return [cls(node, 4, 'robot_1_') for cls in
            (IndependentAwareController, OgesCombinedAwareController, OgesCombinedAwareIpoptController)]


def test_unified_aware_variants_preserve_independent_conditions_and_defaults(aware_controllers, monkeypatch):
    from simlab.controllers import DEFAULT_CONTROLLER_CLASSES
    old, qpoases, ipopt = aware_controllers
    assert old.configuration_snapshot()['parameters']['disturbance_mode'] == 'aware'
    vehicle, arm = snapshot(), snapshot(True)
    feedback = dict(vehicle_disturbance=vehicle, arm_disturbance=arm,
                    control_time_ns=vehicle['posterior_stamp_ns']+200_000_000)
    for controller in (qpoases, ipopt):
        assert type(controller) in DEFAULT_CONTROLLER_CLASSES
        assert controller.disturbance_mode == 'aware' and controller.decrease == 'separate'
        assert controller.vehicle_disturbance_risk == old.vehicle_disturbance_risk
        assert controller.arm_disturbance_risk == old.arm_disturbance_risk
        config = controller.configuration_snapshot()['parameters']
        assert config['solver_backend'] == controller.solver_backend
        assert config['vehicle_disturbance_risk'] == old.vehicle_disturbance_risk
        for part in ('vehicle', 'arm'):
            np.testing.assert_array_equal(getattr(controller, part+'_weights'), getattr(old, part+'_weights'))
    assert ipopt.arm_oges.solver_backend == 'ipopt'
    # The independent reference predates the acceleration feedforward offset.
    for controller in (qpoases, ipopt):
        assert controller.reference_acceleration_feedforward == 1.
        monkeypatch.setattr(controller, 'reference_acceleration_feedforward', 0.)
    for seed in range(16):
        args = inputs(seed)
        expected = evaluate(old, args, feedback=feedback)
        for controller in (qpoases, ipopt):
            actual = evaluate(controller, args, feedback=feedback)
            np.testing.assert_allclose(np.r_[actual[0], actual[1]], np.r_[expected[0], expected[1]],
                                       atol=2e-7, rtol=2e-7)
            assert controller.last_diagnostics['decrease_rows'].shape == (2, 10)
            assert np.all(controller.last_diagnostics['uncertainty_margin'] > 0.)


@pytest.mark.parametrize('index', [1, 2])
def test_unified_aware_preserves_age_and_unobservable_arm_behavior(aware_controllers, monkeypatch, index):
    from scipy.linalg import block_diag
    controller = aware_controllers[index]
    source = Mock(wraps=controller.uvms_policy)
    monkeypatch.setattr(controller, 'uvms_policy', source)
    vehicle, arm = snapshot(), snapshot(True)
    now = vehicle['posterior_stamp_ns']+200_000_000
    feedback = dict(vehicle_disturbance=vehicle, arm_disturbance=arm, control_time_ns=now)
    evaluate(controller, inputs(), feedback=feedback)
    parts = [controller._disturbance_arguments(part, snap, now)
             for part, snap in (('vehicle', vehicle), ('arm', arm))]
    np.testing.assert_allclose(source.call_args.kwargs['uncertainty_factor'], block_diag(parts[0][1], parts[1][1]))
    first = controller.last_diagnostics['uncertainty_margin'].copy()
    feedback['control_time_ns'] += 200_000_000
    evaluate(controller, inputs(), feedback=feedback)
    assert np.all(controller.last_diagnostics['uncertainty_margin'] >= first)
    arm['observable'] = (False, True, True, True)
    evaluate(controller, inputs(), feedback=feedback)
    np.testing.assert_array_equal(source.call_args.kwargs['disturbance_mean'][6:], np.zeros(4))
    assert not source.call_args.kwargs['uncertainty_factor'][6:, :].any()
    assert controller.last_diagnostics['uncertainty_margin'][0] > 0.
    assert controller.last_diagnostics['uncertainty_margin'][1] == 0.
    vehicle['valid'] = False
    with pytest.raises(ValueError, match='invalid/unavailable'):
        evaluate(controller, inputs(), feedback=feedback)


@pytest.mark.parametrize('mean', [False, True])
def test_deployed_solver_variants_match_and_report_their_backend(mean):
    from simlab.controllers import DEFAULT_CONTROLLER_CLASSES
    node = Mock(); node.get_parameter.return_value.value = ''
    classes = ((OgesCombinedMeanController, OgesCombinedMeanIpoptController) if mean else
               (OgesCombinedController, OgesCombinedIpoptController))
    qpoases, ipopt = [cls(node, 4, 'robot_1_') for cls in classes]
    assert all(cls in DEFAULT_CONTROLLER_CLASSES for cls in classes)
    assert qpoases.solver_backend == 'qpoases' and ipopt.solver_backend == 'ipopt'
    assert ipopt.arm_oges.solver_backend == 'ipopt'
    assert qpoases.decrease == ipopt.decrease == 'separate'
    for controller in (qpoases, ipopt):
        assert controller.configuration_snapshot()['parameters']['solver_backend'] == controller.solver_backend
    assert qpoases.vehicle_w_scale == ipopt.vehicle_w_scale
    assert qpoases.arm_w_scale == ipopt.arm_w_scale
    np.testing.assert_array_equal(qpoases.vehicle_weights, ipopt.vehicle_weights)
    np.testing.assert_array_equal(qpoases.arm_weights, ipopt.arm_weights)
    feedback = None
    if mean:
        vehicle, arm = snapshot(), snapshot(True)
        feedback = dict(vehicle_disturbance=vehicle, arm_disturbance=arm,
                        control_time_ns=vehicle['posterior_stamp_ns'])
    for seed in range(16):
        args = inputs(seed)
        a, b = evaluate(qpoases, args, feedback=feedback), evaluate(ipopt, args, feedback=feedback)
        np.testing.assert_allclose(np.r_[a[0], a[1]], np.r_[b[0], b[1]], atol=2e-7, rtol=2e-7)
        assert ipopt.last_diagnostics['decrease_rows'].shape == (2, 10)
    # Arm-only holding also uses the selected backend and preserves the grasper.
    a = qpoases.arm_controller(**inputs()['arm'], dt=.01, feedback=feedback)
    b = ipopt.arm_controller(**inputs()['arm'], dt=.01, feedback=feedback)
    np.testing.assert_allclose(a, b, atol=2e-7, rtol=2e-7)


def test_separate_rows_reproduce_full_production_adapter(controllers, monkeypatch):
    base, unified, _ = controllers
    monkeypatch.setattr(unified, 'reference_acceleration_feedforward', 0.)
    for seed in range(20):
        args = inputs(seed)
        old, new = evaluate(base, args), evaluate(unified, args)
        for a, b in zip(old, new):
            np.testing.assert_allclose(a, b, atol=1e-9, rtol=1e-9)
        assert unified.last_diagnostics['decrease_rows'].shape == (2, 10)
        V = sum(float(base.last_diagnostics_by_component[p]['lyapunov'].item()) for p in ('vehicle', 'arm'))
        assert unified.last_diagnostics['lyapunov'].item() == pytest.approx(V, abs=1e-12)


def test_combined_calls_one_source_function_and_preserves_its_complete_command(controllers, monkeypatch):
    controller = controllers[1]
    source = Mock(wraps=controller.uvms_policy)
    monkeypatch.setattr(controller, 'uvms_policy', source)
    assert not hasattr(controller, 'vehicle_policy')
    monkeypatch.setattr(controller, 'arm_policy', Mock(side_effect=AssertionError('separate arm solve')))
    actual = evaluate(controller, inputs())
    source.assert_called_once()
    # Compare the exact evaluation, avoiding a second warm-started QP call.
    expected = controller.last_evaluation['command']
    np.testing.assert_array_equal(np.r_[actual[0], actual[1]], expected)
    assert controller.last_diagnostics['decrease_rows'].shape == (2, 10)
    assert actual[0].shape == (6,) and actual[1].shape == (5,)


def test_combined_mean_uses_observed_blocks_and_drops_unobservable_arm(controllers, monkeypatch):
    controller = controllers[2]
    source = Mock(wraps=controller.uvms_policy)
    monkeypatch.setattr(controller, 'uvms_policy', source)
    vehicle, arm = snapshot(), snapshot(True)
    feedback = dict(vehicle_disturbance=vehicle, arm_disturbance=arm,
                    control_time_ns=vehicle['posterior_stamp_ns'])
    evaluate(controller, inputs(), feedback=feedback)
    np.testing.assert_array_equal(source.call_args.kwargs['disturbance_mean'], np.r_[vehicle['mean'], arm['mean']])
    assert not source.call_args.kwargs['uncertainty_factor'].any()
    arm['observable'] = (False, True, True, True)
    evaluate(controller, inputs(), feedback=feedback)
    np.testing.assert_array_equal(source.call_args.kwargs['disturbance_mean'], np.r_[vehicle['mean'], np.zeros(4)])


def test_joint_dispatch_preserves_legacy_functions():
    vehicle, arm = Mock(return_value=np.arange(6)), Mock(return_value=np.arange(5))
    args = inputs()
    actual = paired_control(vehicle, arm, **args, feedback={'tick': 4})
    np.testing.assert_array_equal(actual[0], np.arange(6))
    np.testing.assert_array_equal(actual[1], np.arange(5))
    vehicle.assert_called_once_with(**args['vehicle'], dt=.01, feedback={'tick': 4})
    arm.assert_called_once_with(**args['arm'], dt=.01, feedback={'tick': 4})


def test_combined_rejects_bad_output_and_clears_previous_diagnostics(controllers, monkeypatch):
    controller = controllers[1]
    evaluate(controller, inputs())
    assert controller.last_diagnostics is not None
    monkeypatch.setattr(controller, 'uvms_policy', Mock(return_value={'command': np.full(11, np.nan)}))
    with pytest.raises(ValueError, match='invalid bounded CLF'):
        evaluate(controller, inputs())
    assert controller.last_diagnostics is None


def test_rounded_identified_mass_metric_regression(controllers):
    from tools.evaluate_combined_controller import controller_inputs, reference
    x = np.array([.0010467670615358815, -.0005966521526156483, 4.000370182966158,
        .999992788767128, .0008218061293749993, -.0035454665287222823, .0010847651919218227,
        3.1141438007849382, .7528259941632015, .37285617682981204, 2.1604229569612494,
        .01084674359672645, -.007727894312683948, .004745497051463257,
        .02051422668007106, -.06290597969686779, .02795698677764896,
        .027224285143378945, .17744104883908646, -.09854044848370705, -.012367964749203184])
    result = evaluate(controllers[1], dict(**controller_inputs(x, reference('point_to_point', .3)), dt=1/150))
    assert np.isfinite(np.r_[result[0], result[1]]).all()
    assert controllers[1].last_diagnostics['bound_violation'].item() <= 1e-10


def test_unified_mean_matches_independent_mean_with_same_observed_disturbance(controllers, monkeypatch):
    monkeypatch.setattr(controllers[2], 'reference_acceleration_feedforward', 0.)
    from independent_oges import IndependentMeanController
    node = Mock(); node.get_parameter.return_value.value = ''
    independent = IndependentMeanController(node, 4, 'robot_1_')
    vehicle, arm = snapshot(), snapshot(True)
    feedback = dict(vehicle_disturbance=vehicle, arm_disturbance=arm,
                    control_time_ns=vehicle['posterior_stamp_ns'])
    for seed in range(10):
        a = evaluate(independent, inputs(seed), feedback=feedback)
        b = evaluate(controllers[2], inputs(seed), feedback=feedback)
        for x, y in zip(a, b):
            np.testing.assert_allclose(x, y, atol=1e-9, rtol=1e-9)


def test_planner_dispatch_uses_one_combined_call_and_publishes_its_reference(controllers, monkeypatch):
    from test_issued_reference_execution import robot_fixture
    from simlab.motion_planning.trajectory_generators.whole_body import WholeBodyTrajectory
    from simlab.utils.frames import PoseX
    robot, _, _ = robot_fixture()
    controller = controllers[1]
    source = Mock(wraps=controller.uvms_policy)
    monkeypatch.setattr(controller, 'uvms_policy', source)
    robot._planner_output_enabled = True
    robot.active_controller_instance = lambda: controller
    robot.vehicle_controller_fn, robot.arm_controller_fn = controller.vehicle_controller, controller.arm_controller
    sampler = WholeBodyTrajectory([[0., 0., -2., 1., 0., 0., 0., 3.1, .7, .4, 2.1],
        [.1, 0., -2., 1., 0., 0., 0., 3.1, .8, .5, 2.1]], [1.])
    robot._whole_body_motion = dict(sampler=sampler, clock=None, previous=None,
        guard=Mock(), grasper=np.array([.0004]), finished=False)
    robot.world_nwu_to_map_ned = lambda xyz, quat: PoseX.from_pose(
        xyz=xyz, rot=quat, rot_rep='quat_wxyz', frame='NWU').get_pose(frame='NED', rot_rep='euler_xyz')
    robot.try_transform_pose = Mock(side_effect=AssertionError('redundant frame conversion'))
    robot.control_loop_callback()
    source.assert_called_once()
    robot.stop_execution.assert_not_called()
    assert robot._issued_reference.command_stamp_ns is not None
    np.testing.assert_allclose(source.call_args.kwargs['reference'][-5:], robot._issued_reference.reference['q'])


@pytest.mark.parametrize('mode', ['track_reference', 'hold_initial'])
def test_combined_replay_dispatch_preserves_reference_for_publication(mode):
    import time
    from types import SimpleNamespace
    from geometry_msgs.msg import Pose
    from simlab.robot import Robot, ControlMode, ControllerSpec
    from test_replay_reference_targets import publication_fixture
    class Joint:
        def vehicle(self, **kw):
            raise AssertionError('separate vehicle call')
        def arm(self, **kw):
            raise AssertionError('separate arm call')
        def whole_body_controller(self, **kw):
            self.inputs = kw
            return np.zeros(6), np.zeros(5)
    joint = Joint()
    robot = Robot.__new__(Robot); robot.node = Mock()
    robot.prefix, robot.map_frame, robot.world_frame = 'robot_1_', 'robot_1_map', 'world'
    robot.sim_reset_hold, robot.control_mode = False, ControlMode.REPLAY
    state = dict(status='active', sim_time=1., pose=[0.]*6, body_vel=[0.]*6,
                 q=[0.]*4, dq=[0.]*4, grasper_q=[0.], grasper_qdot=[0.], dt=.01)
    robot.get_state = lambda: state
    robot._controllers = {'Combined': ControllerSpec('Combined', joint.vehicle, joint.arm)}
    replay = SimpleNamespace(enabled=True, set_sim_time=Mock(), current_sample_index=lambda: 7,
        feedback_controller_name=lambda: 'Combined', vehicle_subsystem_mode=lambda: mode,
        manipulator_subsystem_mode=lambda: mode,
        vehicle_reference_at=lambda _: ([1.]*6, [2.]*6, [3.]*6),
        arm_reference_at=lambda _: ([4.]*5, [5.]*5, [6.]*5),
        initial_vehicle_pose=lambda: [7.]*6, initial_manipulator_position=lambda: [8.]*5)
    robot.active_controller_instance = lambda: replay
    robot.continuous_vehicle_reference_pose = lambda pose, **_: np.asarray(pose)
    pose = Pose(); pose.orientation.w = 1.
    robot.try_transform_pose = Mock(return_value=pose); robot.reference_pub = Mock()
    publication_fixture(robot); robot._control_tick = time.monotonic()-.01
    robot._control_interval = .01
    robot._control_loop_impl()
    np.testing.assert_array_equal(robot._replay_tracking_reference['pose'], joint.inputs['target_pos'])
    np.testing.assert_array_equal(robot._replay_tracking_reference['q'], joint.inputs['q_ref'])
    robot.publish_commands.assert_called_once_with([0.]*6, [0.]*5)
