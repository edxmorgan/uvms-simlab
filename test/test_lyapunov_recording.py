"""Independent derivative and transport checks for Experiment 3."""
import json
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from simlab.controllers.oges_combined import OgesCombinedController
from simlab.lyapunov_diagnostics import LyapunovRecorder
from test_combined_oges import inputs, evaluate

@pytest.fixture(scope='module')
def controller():
    node = Mock()
    node.get_parameter.return_value.value = ''
    return OgesCombinedController(node, 4, 'robot_1_')


def test_derivative_matches_independent_geometric_state_step(controller):
    evaluate(controller, inputs())
    args = controller.last_evaluation['inputs']
    policy = controller.uvms_policy
    terms = policy.factory('clf_observer', policy.name_in(),
        ['lyapunov_components', 'requested_decrease', 'derivative_drift', 'acceleration_rows'])
    initial = terms(**args)
    acceleration = np.random.default_rng(3).normal(0., .2, 11)
    derivative = (np.asarray(initial['acceleration_rows'])@acceleration[:10]
                  + np.asarray(initial['derivative_drift']).ravel())
    def advance(eps):
        state, reference, velocity = [args[k].copy() for k in
            ('state', 'reference', 'reference_velocity')]
        r = Rotation.from_quat(state[[4, 5, 6, 3]])
        rd = Rotation.from_quat(reference[[4, 5, 6, 3]])
        state[:3] += eps*r.apply(state[7:10])
        state[3:7] = (r*Rotation.from_rotvec(eps*state[10:13])).as_quat()[[3, 0, 1, 2]]
        state[13:18] += eps*state[18:23]
        state[7:13] += eps*acceleration[:6]
        state[18:23] += eps*acceleration[6:]
        reference[:3] += eps*rd.apply(velocity[:3])
        reference[3:7] = (rd*Rotation.from_rotvec(eps*velocity[3:6])).as_quat()[[3, 0, 1, 2]]
        reference[7:] += eps*velocity[6:]
        velocity += eps*args['reference_acceleration']
        return terms(**dict(args, state=state, reference=reference, reference_velocity=velocity))
    eps = 1.e-6
    plus, minus = advance(eps), advance(-eps)
    fd = (np.asarray(plus['lyapunov_components']).ravel()
          -np.asarray(minus['lyapunov_components']).ravel())/(2*eps)
    np.testing.assert_allclose(derivative, fd, atol=2.e-8, rtol=2.e-5)
    d = controller.last_diagnostics
    np.testing.assert_allclose(d['decrease_residual'],
        d['predicted_derivative']+d['requested_decrease']+d['uncertainty_margin'], atol=1.e-10)
    changed = terms(**dict(args, decay_scales=np.array([2., 3.])))
    np.testing.assert_allclose(changed['lyapunov_components'], initial['lyapunov_components'])
    np.testing.assert_allclose(np.asarray(changed['requested_decrease']).ravel(),
        np.asarray(initial['requested_decrease']).ravel()*np.array([2., 3.])/args['decay_scales'])


def test_payload_configuration_changes_and_failure(controller, monkeypatch):
    evaluate(controller, inputs())
    node = Mock()
    node.create_publisher.side_effect = [Mock(), Mock()]
    recorder = LyapunovRecorder(node, 'robot_1_')
    def publish():
        recorder.publish(controller, controller.last_evaluation, control_stamp_ns=10,
            feedback_stamp_ns=8, command_stamp_ns=12, interval_sec=.01,
            published_command=np.zeros(11))
    publish()
    msg = recorder.publisher.publish.call_args.args[0]
    assert msg.valid and msg.feedback_stamp_ns == 8 and msg.command_stamp_ns == 12
    assert len(msg.acceleration_rows) == 20 and len(msg.lyapunov) == 2
    np.testing.assert_array_equal(msg.solver_command, controller.last_evaluation['command'])
    assert list(msg.published_command) == [0.]*11
    publish()
    recorder.configuration_publisher.publish.assert_called_once()
    config = json.loads(recorder.configuration_publisher.publish.call_args.args[0].data)
    assert config['configuration']['controller'] == 'OursQPOASES'
    controller.last_evaluation['inputs']['lower'] = controller.last_evaluation['inputs']['lower'].copy()
    controller.last_evaluation['inputs']['lower'][0] += 1
    publish()
    assert recorder.revision == 2
    updated = json.loads(recorder.configuration_publisher.publish.call_args.args[0].data)
    np.testing.assert_array_equal(updated['solve_parameters']['lower'],
                                  controller.last_evaluation['inputs']['lower'])
    with monkeypatch.context() as patch:
        patch.setattr(controller, 'uvms_policy', Mock(side_effect=RuntimeError('test solver failure')))
        with pytest.raises(ValueError, match='test solver failure'):
            evaluate(controller, inputs())
    publish()
    msg = recorder.publisher.publish.call_args.args[0]
    assert not msg.valid and not msg.lyapunov and not msg.minimum_relaxation
    assert 'test solver failure' in msg.status


def test_command_owner_attaches_only_current_evaluation(controller):
    from simlab.robot import Robot
    robot = SimpleNamespace(lyapunov_recorder=Mock(), _control_feedback_stamp_ns=6)
    args = inputs()
    args['feedback'] = dict(control_time_ns=9)
    Robot._paired_control(robot, controller.vehicle_controller, controller.arm_controller, **args)
    assert robot._pending_lyapunov['owner'] is controller
    assert robot._pending_lyapunov['feedback_stamp_ns'] == 6
    assert robot._pending_lyapunov['evaluation'] is controller.last_evaluation
    Robot._paired_control(robot, lambda **kw: np.zeros(6), lambda **kw: np.zeros(5), **args)
    assert robot._pending_lyapunov is None


def test_no_subscriber_skips_configuration_and_payload_work():
    node = Mock()
    node.create_publisher.side_effect = [Mock(), Mock()]
    recorder = LyapunovRecorder(node, 'robot_1_')
    recorder.publisher.get_subscription_count.return_value = 0
    recorder.publish(object(), None, control_stamp_ns=1, feedback_stamp_ns=1,
        command_stamp_ns=1, interval_sec=.01)
    recorder.publisher.publish.assert_not_called()
    recorder.configuration_publisher.publish.assert_not_called()


def test_effort_limit_updates_are_atomic_and_reach_solver(controller):
    original = {name: np.asarray(value).copy() for name,value in (
        ('vehicle_lower',controller.blue.u_min),('vehicle_upper',controller.blue.u_max),
        ('arm_lower',controller.arm_u_min[:4]),('arm_upper',controller.arm_u_max[:4]))}
    reduced = {key:value*.5 for key,value in original.items()}
    try:
        controller.set_effort_limits(reduced)
        evaluate(controller, inputs())
        args=controller.last_evaluation['inputs']
        np.testing.assert_array_equal(args['lower'][:10], np.r_[reduced['vehicle_lower'],reduced['arm_lower']])
        command=controller.last_evaluation['command']
        assert np.all(command>=args['lower']-1.e-7) and np.all(command<=args['upper']+1.e-7)
        invalid=dict(reduced,arm_upper=[np.nan]*4)
        with pytest.raises(ValueError): controller.set_effort_limits(invalid)
        np.testing.assert_array_equal(controller.blue.u_min,reduced['vehicle_lower'])
    finally:
        controller.set_effort_limits(original)
