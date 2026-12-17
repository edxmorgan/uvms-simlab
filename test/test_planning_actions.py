"""Calculation transport ownership, cancellation and shared server admission."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from threading import Lock
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import rclpy
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node

from simlab.planning_actions import PlanningActions, PlanningAdmission
from simlab.planning_client import PlanningClient
from simlab.motion_planning.kinematics.inverse.base import IKResult


REVISION = hashlib.sha256(b'description').hexdigest()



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
