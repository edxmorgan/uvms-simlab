"""Calculation transport ownership, cancellation and shared server admission."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from threading import Lock
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import rclpy
from rclpy.action import GoalResponse
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node

from simlab.planning_actions import PlanningActions, PlanningAdmission
from simlab.planning_client import PlanningClient
from simlab.motion_planning.kinematics.inverse.base import IKResult


REVISION = hashlib.sha256(b'description').hexdigest()


def test_admission_has_no_queue_and_only_owner_can_release():
    admission = PlanningAdmission()
    assert admission.reserve(.5)
    owner = object()
    deadline = admission.claim(owner)
    assert monotonic() < deadline <= monotonic()+.5
    assert not admission.reserve(.5)
    admission.release(object())
    assert not admission.reserve(.5)
    admission.release(owner)
    assert admission.reserve(.5)


@pytest.mark.parametrize('changes', [dict(robot_prefix='other'), dict(scene_revision='stale'),
    dict(time_limit=0.), dict(time_limit=float('nan')), dict(time_limit=31.),
    dict(request_json='[]'), dict(request_json='{invalid'),
    dict(request_json=json.dumps({'request': {'robot_prefix': 'other', 'scene_revision':REVISION}})),
    dict(request_json=json.dumps({'request': {'robot_prefix': 'r_', 'scene_revision':'old'}}))])
def test_goal_rejects_invalid_identity_without_reserving(changes):
    adapter = PlanningActions.__new__(PlanningActions)
    adapter.node = SimpleNamespace(scene_participant=SimpleNamespace(held=False),
        fcl_world=SimpleNamespace(robot_prefixes={'r_'}), max_calculation_time=30., get_logger=lambda:Mock())
    adapter.engine = SimpleNamespace(description='description')
    adapter.admission = PlanningAdmission()
    request = SimpleNamespace(robot_prefix='r_', scene_revision=REVISION, time_limit=.5,
        request_json=json.dumps({'request':{'robot_prefix':'r_', 'scene_revision':REVISION}}))
    vars(request).update(changes)
    assert adapter.goal(request, 'whole_body') == GoalResponse.REJECT
    assert adapter.admission.reserve(.1)


def test_geometric_vehicle_goal_shares_calculation_admission():
    from simlab.planner_action_server import PlannerActionServer
    from simlab.action import PlanVehicle
    server = SimpleNamespace(scene_participant=SimpleNamespace(held=False),
        fcl_world=SimpleNamespace(robot_prefixes={'r_', 'other_'}), _planners={'Bitstar':None},
        _tag='test', get_logger=lambda:Mock(), _planning_admission=PlanningAdmission())
    assert server._planning_admission.reserve(.5)
    request = PlanVehicle.Goal(robot_prefix='other_', start_xyz=[0.,0.,-1.], goal_xyz=[1.,0.,-1.],
        start_quat_wxyz=[1.,0.,0.,0.], goal_quat_wxyz=[1.,0.,0.,0.], planner_name='Bitstar',
        time_limit=.5, robot_collision_radius=.4)
    assert PlannerActionServer.goal_callback(server, request) == GoalResponse.REJECT
    assert server._planning_admission.handle is None


@pytest.fixture
def transport():
    context = Context()
    rclpy.init(context=context, domain_id=197)
    node = Node('prepared_planning_transport_test', context=context)
    executor = SingleThreadedExecutor(context=context)
    executor.add_node(node)
    node.scene_participant = SimpleNamespace(held=False)
    node.fcl_world = SimpleNamespace(robot_prefixes={'r_', 'other_'})
    node.max_calculation_time = 30.
    node._scene_execution_lock = Lock()
    node._planning_pool = ThreadPoolExecutor(max_workers=1)
    engine = SimpleNamespace(description='description')
    endpoint = dict(status='success', joints=[1.,2.,3.,4.], vehicle_pose=[0.]*6,
                    message='', guarantees=['pose'], diagnostics={})
    engine.solve_endpoint = Mock(return_value=endpoint)
    engine.prepare_vehicle = Mock(return_value={'schema':'vehicle'})
    engine.plan_whole_body = Mock(return_value={'schema':'whole_body'})
    admission = PlanningAdmission()
    actions = PlanningActions(node, engine, admission)
    node.calculation_actions = actions
    client = PlanningClient(node)
    def spin_until(predicate, timeout=3.):
        deadline = monotonic()+timeout
        while not predicate() and monotonic()<deadline:
            executor.spin_once(timeout_sec=.005)
        assert predicate()
    spin_until(client.ready)
    try:
        yield node, engine, client, admission, spin_until
    finally:
        client.close()
        node._planning_pool.shutdown(wait=True)
        actions.close()
        executor.remove_node(node)
        node.destroy_node()
        executor.shutdown()
        context.shutdown()


@pytest.mark.parametrize('kind', ['endpoint', 'vehicle', 'whole_body'])
def test_ros_roundtrip_uses_explicit_engine_and_endpoint_result(transport, kind):
    _, engine, client, admission, spin = transport
    received, failures = [], []
    payload = {'request':{'robot_prefix':'r_', 'scene_revision':REVISION}} if kind=='whole_body' else {}
    kwargs = dict(robot_prefix='r_', scene_revision=REVISION, time_limit=1.,
                  on_success=received.append, on_failure=failures.append)
    if kind == 'endpoint':
        assert client.submit_endpoint('EndpointIK', payload, **kwargs)
    else:
        assert getattr(client, 'submit_'+kind)(payload, **kwargs)
    spin(lambda: bool(received or failures))
    assert not failures
    assert not client.busy
    assert isinstance(received[0], IKResult) if kind=='endpoint' else received[0]['schema']==kind
    assert admission.handle is None
    method = {'endpoint':'solve_endpoint','vehicle':'prepare_vehicle','whole_body':'plan_whole_body'}[kind]
    getattr(engine, method).assert_called_once()


@pytest.mark.parametrize('finish', ['cancel', 'timeout', 'scene_change', 'shutdown'])
def test_ros_cancel_deadline_or_scene_change_never_applies_result(transport, finish):
    node, engine, client, admission, spin = transport
    started = []
    def calculate(payload, deadline, interrupted):
        started.append(True)
        while not interrupted():
            sleep(.002)
        return {'must_not_apply':True}
    engine.prepare_vehicle.side_effect = calculate
    received, failures = [], []
    assert client.submit_vehicle({}, robot_prefix='r_', scene_revision=REVISION,
        time_limit=.1 if finish=='timeout' else 1., on_success=received.append, on_failure=failures.append)
    spin(lambda: bool(started))
    if finish=='cancel':
        client.cancel()
    elif finish=='scene_change':
        node.scene_participant.held = True
    elif finish=='shutdown':
        node.calculation_actions.stop()
    spin(lambda: not client.busy and admission.handle is None)
    assert not received
    if finish!='cancel':
        assert failures


def test_client_pending_acceptance_cancellation_discards_generation(transport):
    _, engine, client, admission, spin = transport
    received, failures = [], []
    assert client.submit_vehicle({}, robot_prefix='r_', scene_revision=REVISION, time_limit=1.,
                                 on_success=received.append, on_failure=failures.append)
    client.cancel()  # send request may already reach server, but no acceptance callback yet.
    spin(lambda: engine.prepare_vehicle.called or admission.handle is None)
    deadline = monotonic()+.1
    spin(lambda: monotonic()>=deadline)
    assert not received and not failures
    assert not client.busy


def test_other_robot_request_is_rejected_without_aborting_owner(transport):
    from threading import Event
    node, engine, client, admission, spin = transport
    release = Event()
    def calculate(payload, deadline, interrupted):
        while not release.is_set() and not interrupted():
            sleep(.002)
        return {'owner':'r_'}
    engine.prepare_vehicle.side_effect = calculate
    first, failures, second, rejected = [], [], [], []
    other = PlanningClient(node)
    try:
        assert client.submit_vehicle({}, robot_prefix='r_', scene_revision=REVISION, time_limit=1.,
                                     on_success=first.append, on_failure=failures.append)
        spin(lambda: admission.handle is not None)
        owner = admission.handle
        assert other.submit_endpoint('EndpointIK', {}, robot_prefix='other_', scene_revision=REVISION,
            time_limit=1., on_success=second.append, on_failure=rejected.append)
        spin(lambda: bool(rejected))
        assert owner.is_active and admission.handle is owner
        assert not engine.solve_endpoint.called
        release.set()
        spin(lambda: bool(first or failures))
        assert first == [{'owner':'r_'}] and not failures and not second
    finally:
        release.set()
        other.close()


def test_client_callbacks_share_robot_control_callback_owner(transport):
    node, _, client, _, _ = transport
    assert client._group is node.default_callback_group


@pytest.mark.parametrize('kind', ['calculation', 'geometric'])
def test_acceptance_dispatch_failure_releases_shared_slot(kind):
    from simlab.planner_action_server import PlannerActionServer
    admission = PlanningAdmission()
    assert admission.reserve(.5)
    handle = Mock()
    handle.execute.side_effect = RuntimeError('executor stopped')
    if kind=='calculation':
        adapter = SimpleNamespace(admission=admission)
        callback = PlanningActions.accepted
    else:
        adapter = SimpleNamespace(_planning_admission=admission, _goal_lock=Lock(),
            _goal_handle=None, _goal_cancellation={}, _tag='test', get_logger=lambda:Mock())
        callback = PlannerActionServer.handle_accepted_callback
    with pytest.raises(RuntimeError, match='executor stopped'):
        callback(adapter, handle)
    assert admission.reserve(.5)


def test_stopped_calculation_executor_returns_failure_and_releases_slot(transport):
    node, _, client, admission, spin = transport
    node._planning_pool.shutdown(wait=True)
    received, failures = [], []
    assert client.submit_vehicle({}, robot_prefix='r_', scene_revision=REVISION, time_limit=1.,
        on_success=received.append, on_failure=failures.append)
    spin(lambda: bool(received or failures))
    assert not received and 'executor unavailable' in failures[0]
    assert admission.reserve(.5)


def test_remote_cancellation_failure_cannot_prevent_local_revocation(transport):
    node, _, client, _, _ = transport
    handle = Mock()
    handle.cancel_goal_async.side_effect = RuntimeError('transport disconnected')
    client._active = {'handle': handle, 'deadline': monotonic()+1.}
    generation = client._generation
    assert client.cancel()
    assert client._generation == generation+1
    assert not client.busy
    handle.cancel_goal_async.assert_called_once()


def test_expired_structured_solver_failure_is_logged_without_losing_diagnostics(transport, monkeypatch):
    node, engine, client, admission, spin = transport
    logger = Mock()
    monkeypatch.setattr(node, 'get_logger', lambda: logger)
    diagnostic = '[task_solver] '+json.dumps(dict(schema='simlab.task_solver.v1',
        request_id='request-timeout', event='solver_output', status='failed',
        reason='Whole-body planning deadline exceeded during RRTConnect search',
        diagnostics=dict(stage='RRTConnect search', collision_checks=123, dynamics_samples=0)))
    def calculate(payload, deadline, progress, interrupted):
        progress(dict(stage='RRTConnect search', collision_checks=120))
        # Simulate a native operation returning just after the action deadline.
        while monotonic() < deadline+.02:
            sleep(.002)
        raise ValueError(diagnostic)
    engine.plan_whole_body.side_effect = calculate
    received, failures = [], []
    payload = dict(diagnostic_id='request-timeout',
                   request=dict(robot_prefix='r_', scene_revision=REVISION))
    assert client.submit_whole_body(payload, robot_prefix='r_', scene_revision=REVISION,
        time_limit=.2, on_success=received.append, on_failure=failures.append)
    spin(lambda: bool(failures) and admission.handle is None)
    assert not received
    assert 'last stage: RRTConnect search' in failures[0]
    records = [call.args[0] for call in logger.debug.call_args_list]
    assert records.count(diagnostic) == 1
    assert 'request-timeout' in logger.warning.call_args.args[0]
    assert 'collision_checks' not in logger.warning.call_args.args[0]


def test_late_success_is_discarded_with_last_stage_without_progress_observer(transport, monkeypatch):
    node, engine, client, admission, spin = transport
    logger = Mock()
    monkeypatch.setattr(node, 'get_logger', lambda: logger)
    def calculate(payload, deadline, progress, interrupted):
        progress(dict(stage='actuator feasibility validation', dynamics_samples=40))
        while monotonic() < deadline+.02:
            sleep(.002)
        return {'must_not_apply':True}
    engine.plan_whole_body.side_effect = calculate
    received, failures = [], []
    payload = dict(diagnostic_id='request-late-success',
                   request=dict(robot_prefix='r_', scene_revision=REVISION))
    assert client.submit_whole_body(payload, robot_prefix='r_', scene_revision=REVISION,
        time_limit=.2, on_success=received.append, on_failure=failures.append)
    spin(lambda: bool(failures) and admission.handle is None)
    assert not received
    assert 'last stage: actuator feasibility validation' in failures[0]
    diagnostic = next(json.loads(call.args[0].removeprefix('[task_solver] '))
                      for call in logger.debug.call_args_list
                      if call.args[0].startswith('[task_solver] '))
    assert diagnostic['request_id'] == 'request-late-success'
    assert diagnostic['status'] == 'failed'
    assert diagnostic['diagnostics']['dynamics_samples'] == 40


@pytest.mark.parametrize('logging_failed', [False, True])
def test_structured_failure_response_is_preserved_and_observers_cannot_strand_slot(
        transport, monkeypatch, logging_failed):
    node, engine, client, admission, spin = transport
    logger = Mock()
    if logging_failed:
        logger.warning.side_effect = RuntimeError('logging unavailable')
    monkeypatch.setattr(node, 'get_logger', lambda: logger)
    diagnostic = '[task_solver] '+json.dumps(dict(event='solver_output', status='failed',
        diagnostics=dict(stage='source endpoint optimization', attempts=['infeasible'])))
    engine.plan_whole_body.side_effect = ValueError(diagnostic)
    received, failures = [], []
    payload = dict(request=dict(robot_prefix='r_', scene_revision=REVISION))
    assert client.submit_whole_body(payload, robot_prefix='r_', scene_revision=REVISION,
        time_limit=1., on_success=received.append, on_failure=failures.append)
    spin(lambda: bool(failures))
    assert not received and failures == [diagnostic]
    assert admission.handle is None and not client.busy
