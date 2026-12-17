"""Exercise real ROS signal handling in isolated owned subprocesses."""
import os
import selectors
import signal
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from simlab import shutdown


@pytest.mark.parametrize('stage', ['executor', 'node'])
@pytest.mark.parametrize('error_type', [RuntimeError, KeyboardInterrupt])
def test_cleanup_continues_after_failure(monkeypatch, stage, error_type):
    calls = []
    error = error_type('cleanup interrupted')
    def cleanup(name):
        calls.append(name)
        if name == stage:
            raise error
    executor = SimpleNamespace(shutdown=lambda: cleanup('executor'))
    node = SimpleNamespace(destroy_node=lambda: cleanup('node'))
    monkeypatch.setattr(shutdown.rclpy, 'try_shutdown', lambda: cleanup('context'))
    with pytest.raises(error_type) as caught:
        shutdown.shutdown_node(node, executor)
    assert caught.value is error
    assert calls == ['executor', 'node', 'context']


@pytest.mark.parametrize('with_node', [False, True])
@pytest.mark.parametrize('with_executor', [False, True])
def test_cleanup_optional_resources(monkeypatch, with_node, with_executor):
    calls = []
    node = SimpleNamespace(destroy_node=lambda: calls.append('node')) if with_node else None
    executor = SimpleNamespace(shutdown=lambda: calls.append('executor')) if with_executor else None
    monkeypatch.setattr(shutdown.rclpy, 'try_shutdown', lambda: calls.append('context'))
    shutdown.shutdown_node(node, executor)
    assert calls == (['executor'] if with_executor else []) + (['node'] if with_node else []) + ['context']


@pytest.mark.parametrize('running', [False, True])
@pytest.mark.parametrize('with_executor', [False, True])
def test_application_shutdown_hook_runs_before_ros_cleanup_even_after_context_shutdown(
        monkeypatch, running, with_executor):
    calls = []
    executor = SimpleNamespace(shutdown=lambda: calls.append('executor')) if with_executor else None
    def prepare_shutdown(*, executor):
        calls.append('prepare')
        assert executor is expected_executor
    expected_executor = executor
    node = SimpleNamespace(context=SimpleNamespace(ok=lambda: running),
                           prepare_shutdown=prepare_shutdown,
                           destroy_node=lambda: calls.append('node'))
    monkeypatch.setattr(shutdown.rclpy, 'try_shutdown', lambda: calls.append('context'))
    shutdown.shutdown_node(node, executor)
    assert calls == ['prepare'] + (['executor'] if with_executor else []) + ['node', 'context']


@pytest.mark.parametrize('stage', ['prepare', 'executor', 'node', 'context'])
@pytest.mark.parametrize('error_type', [RuntimeError, KeyboardInterrupt])
def test_application_shutdown_hook_preserves_all_cleanup_stages_on_failure(
        monkeypatch, stage, error_type):
    calls = []
    error = error_type('cleanup interrupted')
    def cleanup(name):
        calls.append(name)
        if name == stage:
            raise error
    executor = SimpleNamespace(shutdown=lambda: cleanup('executor'))
    node = SimpleNamespace(prepare_shutdown=lambda **_: cleanup('prepare'),
                           destroy_node=lambda: cleanup('node'))
    monkeypatch.setattr(shutdown.rclpy, 'try_shutdown', lambda: cleanup('context'))
    with pytest.raises(error_type) as caught:
        shutdown.shutdown_node(node, executor)
    assert caught.value is error
    assert calls == ['prepare', 'executor', 'node', 'context']


def test_later_cleanup_failure_keeps_existing_finally_exception_semantics(monkeypatch):
    calls = []
    errors = {name: RuntimeError(name) for name in ('prepare', 'executor', 'node', 'context')}
    def cleanup(name):
        calls.append(name)
        raise errors[name]
    executor = SimpleNamespace(shutdown=lambda: cleanup('executor'))
    node = SimpleNamespace(prepare_shutdown=lambda **_: cleanup('prepare'),
                           destroy_node=lambda: cleanup('node'))
    monkeypatch.setattr(shutdown.rclpy, 'try_shutdown', lambda: cleanup('context'))
    with pytest.raises(RuntimeError) as caught:
        shutdown.shutdown_node(node, executor)
    assert caught.value is errors['context']
    assert calls == ['prepare', 'executor', 'node', 'context']
    assert caught.value.__context__ is errors['node']
    assert errors['node'].__context__ is errors['executor']
    assert errors['executor'].__context__ is errors['prepare']


@pytest.mark.parametrize('running', [False, True])
def test_shutdown_race_does_not_mask_live_middleware_errors(monkeypatch, running):
    error = shutdown.rclpy_implementation.RCLError('wait set failed')
    def fail(*args, **kwargs):
        raise error
    monkeypatch.setattr(shutdown.rclpy, 'spin', fail)
    node = SimpleNamespace(context=SimpleNamespace(ok=lambda: running))
    if running:
        with pytest.raises(type(error)):
            shutdown.spin_until_shutdown(node)
    else:
        shutdown.spin_until_shutdown(node)


@pytest.mark.parametrize('stop_signal', [signal.SIGINT, signal.SIGTERM])
def test_idle_planner_exits_without_signal_handler_deadlock(stop_signal):
    code = '''
from types import SimpleNamespace
import simlab.planner_action_server as server
import simlab.planning_engine as engine
engine.PlanningEngine = lambda resource, description, world: SimpleNamespace(description=description)
server.FCLWorld = lambda **kw: SimpleNamespace(vehicle_radius=.4, env_xyz_bounds=(-5,5,-5,5,-5,0))
server.DEFAULT_PLANNER_CLASSES = ()
original = server.PlannerActionServer.__init__
def initialize(self):
    original(self)
    print("READY", flush=True)
server.PlannerActionServer.__init__ = initialize
server.main(args=['--ros-args', '-p', 'robot_description:=test'])
'''
    process = subprocess.Popen([sys.executable, '-u', '-c', code],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        env={**os.environ, 'ROS_DOMAIN_ID': '97'})
    output = b''
    try:
        with selectors.DefaultSelector() as selector:
            selector.register(process.stdout, selectors.EVENT_READ)
            deadline = time.monotonic() + 15
            while b'READY\n' not in output and time.monotonic() < deadline:
                if selector.select(timeout=0.2):
                    chunk = os.read(process.stdout.fileno(), 65536)
                    if not chunk:
                        break
                    output += chunk
        assert b'READY\n' in output, output.decode()
        process.send_signal(stop_signal)
        tail, _ = process.communicate(timeout=4)
        output += tail
        assert process.returncode == 0, output.decode()
        assert b'Traceback' not in output, output.decode()
    finally:
        if process.poll() is None:
            process.kill()
        process.communicate()


@pytest.mark.parametrize('running', [False, True])
@pytest.mark.parametrize('message', ['Unable to convert call argument \'0\' to Python object', 'controller calculation failed'])
def test_subscription_shutdown_conversion_race_is_narrowly_handled(monkeypatch, running, message):
    def fail(*args, **kwargs):
        raise RuntimeError(message)
    monkeypatch.setattr(shutdown.rclpy, 'spin', fail)
    node = SimpleNamespace(context=SimpleNamespace(ok=lambda: running))
    if running or not message.startswith('Unable to convert call argument'):
        with pytest.raises(RuntimeError):
            shutdown.spin_until_shutdown(node)
    else:
        shutdown.spin_until_shutdown(node)


@pytest.mark.parametrize('stage', ['init', 'construct', 'spin'])
def test_node_owner_cleans_context_at_every_startup_stage(monkeypatch, stage):
    calls = []
    error = ValueError('startup failed')
    def step(name):
        calls.append(name)
        if name==stage:
            raise error
    node = SimpleNamespace(context=SimpleNamespace(ok=lambda:True), destroy_node=lambda:step('destroy'))
    monkeypatch.setattr(shutdown.rclpy, 'init', lambda **_:step('init'))
    monkeypatch.setattr(shutdown.rclpy, 'ok', lambda:True)
    monkeypatch.setattr(shutdown.rclpy, 'try_shutdown', lambda:step('context'))
    monkeypatch.setattr(shutdown, 'spin_until_shutdown', lambda _:step('spin'))
    def construct():
        step('construct')
        return node
    with pytest.raises(ValueError) as caught:
        shutdown.run_node(construct)
    assert caught.value is error
    assert calls[-1]=='context'
    assert ('destroy' in calls)==(stage=='spin')


def test_node_owner_does_not_construct_after_initialization_cancel(monkeypatch):
    monkeypatch.setattr(shutdown.rclpy, 'init', lambda **_:None)
    monkeypatch.setattr(shutdown.rclpy, 'ok', lambda:False)
    closed = []
    monkeypatch.setattr(shutdown.rclpy, 'try_shutdown', lambda:closed.append(True))
    factory = Mock()
    shutdown.run_node(factory)
    factory.assert_not_called()
    assert closed==[True]


def test_interactive_constructor_owns_partial_node_until_success(monkeypatch):
    import simlab.interactive_control as controls
    base_destroy = Mock()
    monkeypatch.setattr(controls.Node, '__init__', lambda self,*a,**kw:None)
    monkeypatch.setattr(controls.Node, 'context', property(lambda _:SimpleNamespace(
        ok=lambda:True, get_domain_id=lambda:97)))
    lease = SimpleNamespace(close=Mock())
    monkeypatch.setattr(controls, 'ResourceLease', Mock(return_value=lease))
    monkeypatch.setattr(controls.Node, 'destroy_node', base_destroy)
    backend = SimpleNamespace(close=Mock())
    error = ValueError('native preparation failed')
    def initialize(node):
        node.uvms_backend = backend
        raise error
    monkeypatch.setattr(controls.InteractiveControlsNode, '_initialize', initialize)
    with pytest.raises(ValueError) as caught:
        controls.InteractiveControlsNode()
    assert caught.value is error
    backend.close.assert_called_once()
    base_destroy.assert_called_once()
    lease.close.assert_called_once()


def test_interactive_cleanup_failure_still_destroys_dds_entities(monkeypatch):
    import simlab.interactive_control as controls
    base_destroy = Mock()
    monkeypatch.setattr(controls.Node, 'destroy_node', base_destroy)
    node = controls.InteractiveControlsNode.__new__(controls.InteractiveControlsNode)
    error = ValueError('backend cleanup failed')
    node.uvms_backend = SimpleNamespace(close=Mock(side_effect=error))
    with pytest.raises(ValueError) as caught:
        node.destroy_node()
    assert caught.value is error
    assert node.uvms_backend is None
    base_destroy.assert_called_once()
    node.destroy_node()
    base_destroy.assert_called_once()


@pytest.mark.parametrize('stop_signal', [signal.SIGINT, signal.SIGTERM])
def test_interactive_signal_during_construction_cleans_owned_resources(stop_signal):
    code = '''
from types import SimpleNamespace
from time import sleep
import simlab.interactive_control as controls
def initialize(self):
    self.uvms_backend = SimpleNamespace(close=lambda:print('BACKEND_CLOSED', flush=True))
    print('CONSTRUCTING', flush=True)
    sleep(.5)
controls.InteractiveControlsNode._initialize = initialize
controls.main()
print('EXITED', flush=True)
'''
    process = subprocess.Popen([sys.executable, '-u', '-c', code],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        env={**os.environ, 'ROS_DOMAIN_ID':'96'})
    output = b''
    try:
        with selectors.DefaultSelector() as selector:
            selector.register(process.stdout, selectors.EVENT_READ)
            deadline = time.monotonic()+15
            while b'CONSTRUCTING\n' not in output and time.monotonic()<deadline:
                if selector.select(timeout=.2):
                    chunk = os.read(process.stdout.fileno(), 65536)
                    if not chunk:
                        break
                    output += chunk
        assert b'CONSTRUCTING\n' in output, output.decode()
        process.send_signal(stop_signal)
        tail,_ = process.communicate(timeout=4)
        output += tail
        assert process.returncode==0, output.decode()
        assert b'BACKEND_CLOSED\n' in output and b'EXITED\n' in output, output.decode()
        assert b'Traceback' not in output, output.decode()
    finally:
        if process.poll() is None:
            process.kill()
        process.communicate()


@pytest.mark.parametrize('stage', ['empty', 'world', 'robot', 'execution'])
def test_backend_failed_construction_closes_only_acquired_owners(monkeypatch, stage):
    from simlab.uvms_backend import UVMSBackendCore
    error = ValueError('backend preparation failed')
    world, robot, execution = (SimpleNamespace(close=Mock()) for _ in range(3))
    def initialize(backend, *args):
        if stage!='empty':
            backend.dynamic_world = world
        if stage in ('robot', 'execution'):
            backend.robots.append(robot)
        if stage=='execution':
            backend.motion_execution_server = execution
        raise error
    monkeypatch.setattr(UVMSBackendCore, '_initialize', initialize)
    with pytest.raises(ValueError) as caught:
        UVMSBackendCore(Mock(), '', None, '', '', '', '', None)
    assert caught.value is error
    assert world.close.call_count==(stage!='empty')
    assert robot.close.call_count==(stage in ('robot', 'execution'))
    assert execution.close.call_count==(stage=='execution')


def test_backend_cleanup_failure_does_not_skip_other_acquired_owners(monkeypatch):
    from simlab.uvms_backend import UVMSBackendCore
    monkeypatch.setattr(UVMSBackendCore, '_initialize', lambda *args:None)
    backend = UVMSBackendCore(Mock(), '', None, '', '', '', '', None)
    error = RuntimeError('execution cleanup failed')
    backend.dynamic_world = SimpleNamespace(close=Mock())
    backend.robots.append(SimpleNamespace(close=Mock()))
    backend.motion_execution_server = SimpleNamespace(close=Mock(side_effect=error))
    world, robot, execution = backend.dynamic_world, backend.robots[0], backend.motion_execution_server
    with pytest.raises(RuntimeError) as caught:
        backend.close()
    assert caught.value is error
    for resource in (world, robot, execution):
        resource.close.assert_called_once()
    assert backend.robots==[] and backend.dynamic_world is None and backend.motion_execution_server is None
    backend.close()
    for resource in (world, robot, execution):
        resource.close.assert_called_once()


def test_backend_startup_preserves_primary_error_when_cleanup_also_fails(monkeypatch):
    from simlab.uvms_backend import UVMSBackendCore
    primary = ValueError('source export invalid')
    def initialize(backend, *args):
        backend.dynamic_world = SimpleNamespace(close=Mock(side_effect=RuntimeError('cleanup failed')))
        raise primary
    monkeypatch.setattr(UVMSBackendCore, '_initialize', initialize)
    with pytest.raises(ValueError) as caught:
        UVMSBackendCore(Mock(), '', None, '', '', '', '', None)
    assert caught.value is primary
    assert 'cleanup failed' in primary.__notes__[0]


@pytest.mark.parametrize('stage', ['generator', 'client', 'input'])
def test_robot_failed_construction_releases_transferred_resources(monkeypatch, stage):
    from simlab.robot import Robot
    error = ValueError('robot preparation failed')
    generator = SimpleNamespace(close=Mock())
    client = SimpleNamespace(close=Mock())
    controller = SimpleNamespace(stop=False)
    def initialize(robot, *args):
        if stage in ('client','input'):
            robot.planning_client = client
        if stage=='input':
            robot.ps4_controller = controller
        raise error
    monkeypatch.setattr(Robot, '_initialize', initialize)
    with pytest.raises(ValueError) as caught:
        Robot(Mock(), None, 0, 4, 'r_', vehicle_cart_traj=generator)
    assert caught.value is error
    generator.close.assert_called_once()
    assert client.close.call_count==(stage in ('client','input'))
    assert controller.stop==(stage=='input')


def test_robot_cleanup_runs_remaining_owners_after_client_failure(monkeypatch):
    from simlab.robot import Robot
    monkeypatch.setattr(Robot, '_initialize', lambda *args:None)
    generator = SimpleNamespace(close=Mock())
    robot = Robot(Mock(), None, 0, 4, 'r_', vehicle_cart_traj=generator)
    error = RuntimeError('client cleanup failed')
    client = SimpleNamespace(close=Mock(side_effect=error))
    robot.planning_client = client
    with pytest.raises(RuntimeError) as caught:
        robot.close()
    assert caught.value is error
    client.close.assert_called_once()
    generator.close.assert_called_once()
    robot.close()
    client.close.assert_called_once()
    generator.close.assert_called_once()


def test_robot_releases_shared_recording_participant_on_shutdown(monkeypatch):
    from simlab.robot import Robot
    monkeypatch.setattr(Robot, '_initialize', lambda *args:None)
    robot = Robot(Mock(), None, 0, 4, 'r_')
    robot.recording_coordinator = Mock()
    robot._replay_record_participant = 'r_:pass1'
    robot._replay_record_session_id = 'session1'
    robot._replay_record_ready = False
    robot.close()
    robot.recording_coordinator.release_replay_recording.assert_called_once_with('r_:pass1', 'session1')
    robot.recording_coordinator.stop.assert_not_called()
    assert robot._replay_record_participant is None


def test_interactive_execution_owns_a_single_thread_executor(monkeypatch):
    import simlab.interactive_control as controls
    from rclpy.executors import SingleThreadedExecutor
    run = Mock()
    monkeypatch.setattr(controls, 'run_node', run)
    controls.main(args=['--ros-args'])
    run.assert_called_once_with(controls.InteractiveControlsNode, args=['--ros-args'],
                                executor_factory=SingleThreadedExecutor)


def test_explicit_executor_is_used_and_closed_with_node(monkeypatch):
    calls = []
    node = SimpleNamespace(context=SimpleNamespace(ok=lambda: True),
                           destroy_node=lambda: calls.append('node'))
    executor = SimpleNamespace(shutdown=lambda: calls.append('executor'))
    factory = Mock(return_value=executor)
    monkeypatch.setattr(shutdown.rclpy, 'init', lambda **_: None)
    monkeypatch.setattr(shutdown.rclpy, 'ok', lambda: True)
    monkeypatch.setattr(shutdown.rclpy, 'try_shutdown', lambda: calls.append('context'))
    spin = Mock()
    monkeypatch.setattr(shutdown, 'spin_until_shutdown', spin)
    shutdown.run_node(lambda: node, executor_factory=factory)
    factory.assert_called_once_with(context=node.context)
    spin.assert_called_once_with(node, executor)
    assert calls == ['executor', 'node', 'context']
