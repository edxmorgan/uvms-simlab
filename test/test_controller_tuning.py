import json
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from simlab.controller_configuration import controller_configuration
from simlab.controllers.pid import LowLevelPidController
from simlab.controller_tuning import ControllerTuningPanel, read_profile, write_profile


class TestPid(LowLevelPidController):
    __test__ = False
    configuration_fields = ('kp', 'ki', 'kd', 'arm_kp', 'arm_ki', 'arm_kd')


def make_robot(prefix='robot_real_'):
    pid = TestPid.__new__(TestPid)
    pid.arm_dof = 4
    for field in ('kp', 'ki', 'kd'):
        setattr(pid, field, np.ones(6))
        setattr(pid, 'arm_'+field, np.ones(5))
    pid.vehicle_pid_i_buffer = np.ones(6)
    pid.arm_pid_i_buffer = np.ones(5)
    robot = SimpleNamespace(prefix=prefix, status='active', sim_reset_hold=False,
        execution_gate=SimpleNamespace(authorized=False, releasing=False),
        controller_instance=lambda name: pid if name == 'PID' else None,
        list_controllers=lambda: ['PID'], _controller_is_replay=lambda c: False, _record_controller_context=Mock())
    return robot, pid


def configure(robot, gains=None, operation='set_gains'):
    return json.loads(controller_configuration(robot, SimpleNamespace(controller_name='PID',
        operation=operation, gains_json=json.dumps(gains), model_profile='unused')))


def test_hardware_accepts_pid_and_resets_only_changed_ki_without_starting_motion():
    robot, pid = make_robot()
    result = configure(robot, {'arm_kp': [2, 3, 4, 5, 6], 'arm_ki': [0]*5})
    assert result['parameters']['arm_kp'] == [2, 3, 4, 5, 6]
    assert result['tuning']['can_apply']
    assert not robot.execution_gate.authorized
    np.testing.assert_array_equal(pid.kp, np.ones(6))
    assert not pid.arm_pid_i_buffer.any()
    assert pid.vehicle_pid_i_buffer.all()
    robot._record_controller_context.assert_called_once()


@pytest.mark.parametrize('bad', [[1, 2], [float('nan')]*5, [-1]*5, [float('inf')]*5])
def test_invalid_batch_does_not_partially_apply_or_reset(bad):
    robot, pid = make_robot()
    with pytest.raises(ValueError):
        configure(robot, {'arm_kp': [9]*5, 'arm_kd': bad})
    np.testing.assert_array_equal(pid.arm_kp, np.ones(5))
    assert pid.arm_pid_i_buffer.all()
    robot._record_controller_context.assert_not_called()


@pytest.mark.parametrize('flag', ['releasing'])
def test_release_transition_blocks_both_sim_and_hardware_even_when_sim_hold_is_true(flag):
    for prefix in ('robot_1_', 'robot_real_'):
        robot, pid = make_robot(prefix)
        robot.sim_reset_hold = True
        setattr(robot.execution_gate, flag, True)
        assert not configure(robot, operation='get')['tuning']['can_apply']
        with pytest.raises(ValueError, match='release'):
            configure(robot, {'kp': [9]*6})
        assert (pid.kp == 1).all()


def test_hardware_model_and_limit_changes_still_rejected():
    robot, pid = make_robot()
    with pytest.raises(ValueError, match='simulation-only'):
        configure(robot, operation='set_model')
    with pytest.raises(ValueError, match='gain arrays'):
        configure(robot, {'arm_u_max': [100]*5})


def test_scene_transition_rejects_gain_change():
    robot, _ = make_robot()
    robot.scene_switch_hold = True
    with pytest.raises(ValueError, match='transition'):
        configure(robot, {'kp': [9]*6})


def test_profile_round_trip_and_wrong_controller(tmp_path):
    path = tmp_path/'pid.yaml'
    gains = {'arm_kp': [1., 2., 3., 4., 5.]}
    write_profile(path, 'PID', gains)
    assert read_profile(path, 'PID') == gains
    with pytest.raises(ValueError, match='SMC'):
        read_profile(path, 'SMC')


@pytest.fixture
def panel(monkeypatch):
    import tkinter as tk
    from simlab import controller_tuning
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip('Tk display unavailable')
    root.withdraw()
    robots = [make_robot('robot_1_'), make_robot('robot_2_')]
    class Client:
        def service_is_ready(self): return True
        def call_async(self, req):
            future = Future()
            try:
                data = ({'robots': [{'index': i, 'prefix': r.prefix, 'controllers': ['PID']} for i, (r, _) in enumerate(robots)]}
                        if req.operation == 'list' else json.loads(controller_configuration(robots[req.robot_index][0], req)))
                response = SimpleNamespace(success=True, configuration_json=json.dumps(data))
            except Exception as error:
                response = SimpleNamespace(success=False, message=str(error))
            future.set_result(response)
            return future
    monkeypatch.setattr(controller_tuning.rclpy, 'spin_once', lambda *a, **k: None)
    monkeypatch.setattr(controller_tuning.rclpy, 'ok', lambda: True)
    ui = ControllerTuningPanel(root, SimpleNamespace(create_client=lambda *a: Client()))
    ui.tick(); ui.tick(); ui.tick()
    yield ui, robots
    root.destroy()


def test_panel_apply_undo_and_robot_isolation(panel):
    ui, robots = panel
    entry = ui.entries['arm_kp']
    entry.delete(0, 'end'); entry.insert(0, '[7, 1, 1, 1, 1]')
    ui.apply()
    assert str(ui.robot.cget('state')) == 'disabled'
    ui.tick(); ui.tick()
    assert robots[0][1].arm_kp[0] == 7
    assert robots[1][1].arm_kp[0] == 1
    assert ui.entries['arm_kp'].get() == '[7.0, 1.0, 1.0, 1.0, 1.0]'
    ui.robot.current(1); ui.refresh(); ui.tick()
    with pytest.raises(ValueError, match='No previous'):
        ui.restore()
    ui.robot.current(0); ui.refresh(); ui.tick()
    ui.restore(); ui.tick(); ui.tick()
    assert robots[0][1].arm_kp[0] == 1
    assert not ui.undo


def test_panel_server_rechecks_transition_after_preflight(panel):
    ui, robots = panel
    ui.apply()
    robots[0][0].scene_switch_hold = True
    ui.tick(); ui.tick(); ui.tick()
    assert 'transition' in ui.status.get()
    assert not ui.undo
    assert robots[0][1].arm_pid_i_buffer.all()


def test_panel_rejected_edit_reloads_effective_values(panel):
    ui, robots = panel
    for field, value in [('arm_kp', '[9,9,9,9,9]'), ('arm_kd', '[-1,-1,-1,-1,-1]')]:
        ui.entries[field].delete(0, 'end')
        ui.entries[field].insert(0, value)
    ui.apply()
    ui.tick(); ui.tick(); ui.tick()
    np.testing.assert_array_equal(robots[0][1].arm_kp, np.ones(5))
    assert json.loads(ui.entries['arm_kp'].get()) == [1.]*5
    assert json.loads(ui.entries['arm_kd'].get()) == [1.]*5
    assert 'Apply failed' in ui.status.get()
    assert 'Effective parameters reloaded' in ui.status.get()
    assert not ui.undo


def test_panel_save_uses_backend_gains_and_load_does_not_apply(panel, tmp_path, monkeypatch):
    from simlab import controller_tuning
    ui, robots = panel
    path = tmp_path/'saved.yaml'
    monkeypatch.setattr(controller_tuning.filedialog, 'asksaveasfilename', lambda **k: str(path))
    entry = ui.entries['arm_kp']
    entry.delete(0, 'end'); entry.insert(0, '99')
    ui.save(); ui.tick()
    assert read_profile(path, 'PID')['arm_kp'][0] == 1
    gains = read_profile(path, 'PID'); gains['arm_kp'][0] = 8
    write_profile(path, 'PID', gains)
    monkeypatch.setattr(controller_tuning.filedialog, 'askopenfilename', lambda **k: str(path))
    ui.load()
    assert json.loads(ui.entries['arm_kp'].get()) == [8., 1., 1., 1., 1.]
    assert robots[0][1].arm_kp[0] == 1


def test_configuration_service_lists_and_routes_robot_indices():
    from simlab.uvms_backend import UVMSBackendCore
    from simlab.srv import ControllerConfiguration
    robots = [make_robot('robot_1_')[0], make_robot('robot_real_')[0]]
    backend = SimpleNamespace(robots=robots, _robot_for_api=lambda i: robots[i] if 0 <= i < 2 else None)
    req = ControllerConfiguration.Request(operation='list', controller_name='PID')
    result = UVMSBackendCore._controller_configuration_callback(backend, req, ControllerConfiguration.Response())
    assert result.success
    assert json.loads(result.configuration_json)['robots'] == [
        {'index': 0, 'prefix': 'robot_1_', 'controllers': ['PID']}, {'index': 1, 'prefix': 'robot_real_', 'controllers': ['PID']}]
    req.operation = 'get'; req.robot_index = 1
    result = UVMSBackendCore._controller_configuration_callback(backend, req, ControllerConfiguration.Response())
    assert json.loads(result.configuration_json)['tuning']['robot_prefix'] == 'robot_real_'
    req.robot_index = 9
    result = UVMSBackendCore._controller_configuration_callback(backend, req, ControllerConfiguration.Response())
    assert not result.success


def test_live_gain_update_changes_next_exported_pid_output():
    from test_arm_pid_windup import controller
    pid = controller()
    pid.configuration_fields = ('arm_kp', 'arm_ki', 'arm_kd')
    pid.tuning_fields = {k:v for k,v in pid.tuning_fields.items() if k.startswith('arm_')}
    pid.arm_ki[:] = 0
    robot, _ = make_robot()
    robot.controller_instance = lambda name: pid if name == 'PID' else None
    robot.execution_gate.authorized = True
    robot.arm_controller_fn = pid.arm_controller
    q = np.array([2.834, .629, .416, .211, .0004])
    target = q.copy(); target[0] += .02
    def output():
        return pid.arm_controller(q, np.zeros(5), target, np.zeros(5), np.zeros(5), .005)
    before = output()
    gains = pid.arm_kp.copy(); gains[0] *= 2
    result = configure(robot, {'arm_kp': gains.tolist()})
    after = output()
    assert result['tuning']['controllers']['arm'] == 'PID'
    assert robot.execution_gate.authorized
    assert after[0] != before[0]
    np.testing.assert_allclose(after[1:], before[1:])


def test_kp_edit_keeps_integral_and_ki_edit_clears_only_changed_axis():
    robot, pid = make_robot()
    robot.execution_gate.authorized = True
    configure(robot, {'arm_kp': [2]*5})
    assert pid.arm_pid_i_buffer.all() and pid.vehicle_pid_i_buffer.all()
    configure(robot, {'arm_ki': [1, 2, 1, 1, 1]})
    np.testing.assert_array_equal(pid.arm_pid_i_buffer, [1, 0, 1, 1, 1])
    assert pid.vehicle_pid_i_buffer.all()


@pytest.mark.parametrize('controller_name,field', [('InvDyn', 'arm_kp'), ('SMC', 'arm_surface')])
def test_other_controllers_live_update_changes_output_and_profile_roundtrip(controller_name, field, tmp_path):
    from simlab.controllers.invDyn import LowLevelInvDynController
    from simlab.controllers.sliding_mode import SlidingModeController
    cls = {'InvDyn': LowLevelInvDynController, 'SMC': SlidingModeController}[controller_name]
    parameters = {}
    node = Mock()
    node.has_parameter.side_effect = lambda name: name in parameters
    node.declare_parameter.side_effect = lambda name, value: parameters.setdefault(name, value)
    node.get_parameter.side_effect = lambda name: SimpleNamespace(value=parameters[name])
    c = cls(node, 4, 'robot_real_')
    robot, _ = make_robot()
    robot.controller_instance = lambda name: c if name == controller_name else None
    robot.execution_gate.authorized = True
    q = np.array([2.834, .629, .416, .211, .0004])
    target = q.copy(); target[0] += .005
    def output():
        return c.arm_controller(q, np.zeros(5), target, np.zeros(5), np.zeros(5), .005)
    before = output()
    values = getattr(c, field).copy(); values[0] *= 1.5
    request = SimpleNamespace(controller_name=controller_name, operation='set_gains',
                              gains_json=json.dumps({field: values.tolist()}))
    result = json.loads(controller_configuration(robot, request))
    assert output()[0] != before[0]
    assert robot.execution_gate.authorized
    path = tmp_path/'profile.yaml'
    write_profile(path, controller_name, {k: result['parameters'][k] for k in c.tuning_fields})
    parameters[f'robot_real_{controller_name.lower()}_profile'] = str(path)
    restored = cls(node, 4, 'robot_real_')
    np.testing.assert_array_equal(getattr(restored, field), values)
    other = cls(node, 4, 'robot_2_')
    original = getattr(other, field).copy()
    getattr(restored, field)[0] += 1
    np.testing.assert_array_equal(getattr(other, field), original)


def test_arbitrary_controller_schema_accepts_scalar_and_matrix_atomically():
    from simlab.controllers.base import ControllerTemplate
    class Custom(ControllerTemplate):
        registry_name = 'Custom'
        configuration_fields = ('weight', 'matrix')
        tuning_fields = {'weight': {'component': 'vehicle', 'minimum': -2, 'maximum': 2},
                         'matrix': {'component': 'arm'}}
        def vehicle_controller(self, *args): pass
        def arm_controller(self, *args): pass
    c = Custom(Mock()); c.weight = np.array(1.); c.matrix = np.eye(2)
    robot, _ = make_robot()
    robot.controller_instance = lambda name: c if name == 'Custom' else None
    request = SimpleNamespace(controller_name='Custom', operation='set_gains',
                              gains_json=json.dumps({'weight': -1., 'matrix': [[1.,2.],[3.,4.]]}))
    result = json.loads(controller_configuration(robot, request))
    assert result['parameters']['weight'] == -1
    assert result['tuning_schema']['matrix']['shape'] == [2,2]
    request.gains_json = json.dumps({'weight': 0., 'matrix': [[1.]]})
    with pytest.raises(ValueError): controller_configuration(robot, request)
    assert c.weight == -1
    request.gains_json = json.dumps({'weight': True})
    with pytest.raises(ValueError): controller_configuration(robot, request)


@pytest.mark.parametrize('interrupted', [False, True])
def test_main_cleans_up_normal_and_ctrl_c_exit(monkeypatch, interrupted):
    from simlab import controller_tuning as module
    root, node, panel = Mock(), Mock(), Mock()
    if interrupted:
        root.mainloop.side_effect = KeyboardInterrupt
    monkeypatch.setattr(module.tk, 'Tk', lambda: root)
    monkeypatch.setattr(module, 'ControllerTuningPanel', lambda *args: panel)
    monkeypatch.setattr(module.rclpy, 'init', Mock())
    monkeypatch.setattr(module.rclpy, 'create_node', lambda *args: node)
    shutdown = Mock()
    monkeypatch.setattr(module.rclpy, 'try_shutdown', shutdown)
    module.main(['controller_tuning'])
    panel.close.assert_called_once()
    node.destroy_node.assert_called_once()
    shutdown.assert_called_once()


def test_panel_close_is_idempotent():
    panel = ControllerTuningPanel.__new__(ControllerTuningPanel)
    panel.root = Mock(); panel.closed = False
    panel.close(); panel.close(); panel.tick()
    panel.root.destroy.assert_called_once()


def combined_tuning_commands(controller, *, vehicle_state=None, vehicle_target=None,
                             arm_position=None, arm_velocity=None, arm_target=None, dt=.005):
    """Use the same paired dispatch as active unified control."""
    from simlab.controllers.base import paired_control
    state = np.array([0., 0., -1., 0., 0., 0., 0., 0., 0., 0., 0., 0.]) if vehicle_state is None else vehicle_state
    position = np.array([2.834, .629, .416, .211, .0004]) if arm_position is None else arm_position
    return paired_control(controller.vehicle_controller, controller.arm_controller,
        vehicle=dict(state=state, target_pos=state[:6] if vehicle_target is None else vehicle_target,
                     target_vel=np.zeros(6), target_acc=np.zeros(6)),
        arm=dict(q=position, q_dot=np.zeros(5) if arm_velocity is None else arm_velocity,
                 q_ref=position if arm_target is None else arm_target,
                 dq_ref=np.zeros(5), ddq_ref=np.zeros(5)), dt=dt)


def test_optional_controller_declares_effective_parameters_and_live_weights(tmp_path):
    pytest.importorskip('namor')
    from simlab.controllers.oges_combined import OgesCombinedController
    cls = OgesCombinedController
    name = 'OursQPOASES'
    parameters = {}
    node = Mock()
    node.has_parameter.side_effect = lambda key: key in parameters
    node.declare_parameter.side_effect = lambda key, value: parameters.setdefault(key, value)
    node.get_parameter.side_effect = lambda key: SimpleNamespace(value=parameters[key])
    c = cls(node, 4, 'robot_real_')
    robot, _ = make_robot()
    robot.controller_instance = lambda n: c if n == name else None
    request = SimpleNamespace(controller_name=name, operation='get')
    result = json.loads(controller_configuration(robot, request))
    assert 'vehicle_weights' in result['tuning_schema']
    assert 'vehicle_model' not in result['tuning_schema']
    request.operation = 'set_gains'
    request.gains_json = json.dumps({'vehicle_w_scale': .2, 'grasper_kp': 500.})
    updated = json.loads(controller_configuration(robot, request))
    assert updated['parameters']['vehicle_w_scale'] == .2
    assert c.grasper_kp == 500.
    path = tmp_path / 'saved.yaml'
    write_profile(path, name, {key: updated['parameters'][key] for key in c.tuning_fields})
    parameters[f'robot_real_{name.lower()}_profile'] = str(path)
    restored = cls(node, 4, 'robot_real_')
    for key in c.tuning_fields:
        np.testing.assert_array_equal(getattr(restored, key), getattr(c, key))
    restored.apply_gains({'grasper_kp': 250.})
    assert c.grasper_kp == 500.
    # The actual controller API receives the edited scaling on the next call.
    c.uvms_policy = Mock(wraps=c.uvms_policy)
    combined_tuning_commands(c)
    c.uvms_policy.assert_called_once()
    np.testing.assert_array_equal(c.uvms_policy.call_args.kwargs['decay_scales'], [.2, c.arm_w_scale])


def test_ours_hardware_arm_live_edit_changes_native_policy_output_atomically():
    pytest.importorskip('namor')
    from simlab.controllers.oges_combined import OgesCombinedController
    parameters = {}
    node = Mock()
    node.has_parameter.side_effect = lambda key: key in parameters
    node.declare_parameter.side_effect = lambda key, value: parameters.setdefault(key, value)
    node.get_parameter.side_effect = lambda key: SimpleNamespace(value=parameters[key])
    controller = OgesCombinedController(node, 4, 'robot_real_')
    robot, _ = make_robot()
    robot.controller_instance = lambda name: controller if name == 'OursQPOASES' else None
    robot.arm_controller_fn = controller.arm_controller
    robot.execution_gate.authorized = True
    q = np.array([2.834, .629, .416, .211, .0004])
    target = q.copy(); target[:4] += [.02, -.015, .01, -.01]
    zero = np.zeros(5)
    def output():
        return combined_tuning_commands(controller, arm_position=q, arm_target=target)[1]
    def update(gains):
        return json.loads(controller_configuration(robot, SimpleNamespace(
            controller_name='OursQPOASES', operation='set_gains', gains_json=json.dumps(gains))))
    before = output()
    result = update({'arm_w_scale': .1})
    after = output()
    assert result['tuning']['controllers']['arm'] == 'OursQPOASES'
    assert result['parameters']['arm_w_scale'] == .1
    assert np.linalg.norm(after[:4]-before[:4]) > .01
    # The arm component comes from the actual unified Namor solve.
    np.testing.assert_array_equal(after[4:], before[4:])
    effective = controller.configuration_snapshot()
    with pytest.raises(ValueError, match='positive'):
        update({'arm_w_scale': 0., 'arm_weights': [[0.]]*16,
                'grasper_kp': 0., 'grasper_kd': 0.})
    assert controller.configuration_snapshot() == effective
    np.testing.assert_array_equal(output(), after)
    assert robot.execution_gate.authorized


@pytest.mark.parametrize('part,n', [('arm', 4), ('vehicle', 6)])
def test_every_ours_editor_field_reaches_registered_native_policy(panel, part, n):
    """Exercise actual cells, JSON service routing, registry and source command."""
    pytest.importorskip('namor')
    from simlab.controllers.oges_combined import OgesCombinedController
    from simlab.robot import Robot, ControllerSpec
    from simlab.srv import ControllerConfiguration
    from simlab.uvms_backend import UVMSBackendCore
    ui, _ = panel
    parameters = {}; node = Mock()
    node.has_parameter.side_effect = lambda key: key in parameters
    node.declare_parameter.side_effect = lambda key, value: parameters.setdefault(key, value)
    node.get_parameter.side_effect = lambda key: SimpleNamespace(value=parameters[key])
    controller = OgesCombinedController(node, 4, 'robot_real_')
    r = Robot.__new__(Robot)
    r.prefix = 'robot_real_'; r.status = 'active'; r.sim_reset_hold = False
    r.execution_gate = SimpleNamespace(authorized=True, releasing=False)
    r._controllers = {'OursQPOASES': ControllerSpec('OursQPOASES', controller.vehicle_controller, controller.arm_controller)}
    r.arm_controller_fn, r.vehicle_controller_fn = controller.arm_controller, controller.vehicle_controller
    assert r.controller_instance('OursQPOASES') is r.arm_controller_fn.__self__
    backend = SimpleNamespace(_robot_for_api=lambda i: r if i == 0 else None)
    class Client:
        def service_is_ready(self): return True
        def call_async(self, request):
            future = Future()
            future.set_result(UVMSBackendCore._controller_configuration_callback(
                backend, request, ControllerConfiguration.Response()))
            return future
    ui.client = Client()
    ui.robots = [dict(index=0, prefix=r.prefix, controllers=['OursQPOASES'])]
    ui.controller.set('OursQPOASES'); ui.component.set(part)
    baseline = {key: np.asarray(getattr(controller, key)).copy() for key in controller.tuning_fields}
    rng = np.random.default_rng(2511)
    q = np.array([2.834, .629, .416, .211, .0004]) if part == 'arm' else np.array([0., 0., -1., .1, -.1, .2])
    samples = [(rng.normal(0, .015, q.size), q+rng.normal(0, .025, q.size)) for _ in range(12)]
    def outputs():
        if part == 'arm':
            return np.array([combined_tuning_commands(controller, arm_position=q, arm_velocity=v,
                                                     arm_target=target)[1] for v, target in samples])
        return np.array([combined_tuning_commands(controller, vehicle_state=np.r_[q, v],
                                                 vehicle_target=target)[0] for v, target in samples])
    fields = [(part+'_weights', i) for i in range(4*n)] + [(part+'_w_scale', None)]
    if part == 'arm': fields += [('grasper_kp', None), ('grasper_kd', None)]
    for field, index in fields:
        controller.apply_gains(baseline)
        ui.refresh(); ui.tick()
        before = outputs()
        value = baseline[field].copy()
        if index is None:
            value = .5 if field == 'grasper_kd' else float(value)*1.25
            entry = ui.entries[field]
        else:
            value[index, 0] *= .8 if index//n == 2 else 1.25
            entry = ui.entries[field].cells[index][0]
        entry.delete(0, 'end')
        entry.insert(0, str(float(value[index, 0]) if index is not None else value))
        ui.apply(); ui.tick(); ui.tick()
        assert 'Applied and verified' in ui.status.get(), (field, index, ui.status.get())
        np.testing.assert_array_equal(getattr(controller, field), value)
        assert np.max(np.abs(outputs()-before)) > 1e-9, (field, index)
    controller.apply_gains(baseline)
    # Reject invalid coupled weights without changing any member of the batch.
    invalid = baseline[part+'_weights'].copy()
    invalid[2*n, 0] = 2*np.sqrt(invalid[0, 0]*invalid[n, 0])
    before = controller.configuration_snapshot()
    with pytest.raises(ValueError, match='positive-definiteness'):
        controller.apply_gains({part+'_w_scale': .2, part+'_weights': invalid})
    assert controller.configuration_snapshot() == before



@pytest.mark.parametrize('column_vector', [False, True])
def test_weight_grid_edits_one_axis_without_reordering_other_weights(panel, column_vector):
    from simlab.controller_tuning import WeightGrid
    ui, _ = panel
    values = list(range(1, 25))
    original = [[v] for v in values] if column_vector else values
    grid = WeightGrid(ui.grid, original, {
        'axes': ['Surge', 'Sway', 'Heave', 'Roll', 'Pitch', 'Yaw'],
        'groups': ['a1', 'a2', 'a12 (cross)', 'ac']})
    assert json.loads(grid.get()) == original
    # Heave's a2 is index 6+2 in the native block layout.
    cell, label = grid.cells[8]
    assert label == 'Heave / a2'
    cell.delete(0, 'end'); cell.insert(0, '2.75')
    expected = original.copy(); expected[8] = [2.75] if column_vector else 2.75
    assert json.loads(grid.get()) == expected
    grid.configure(state='disabled')
    assert all(str(cell.cget('state')) == 'disabled' for cell, _ in grid.cells.values())
    grid.configure(state='normal')
    cell.delete(0, 'end'); cell.insert(0, 'nan')
    with pytest.raises(ValueError, match='Heave / a2'):
        grid.get()
    grid.destroy()


def test_startup_profile_validation_does_not_partially_mutate(tmp_path):
    pid = TestPid.__new__(TestPid)
    pid.robot_prefix = 'robot_real_'
    pid.node = Mock()
    path = tmp_path / 'invalid.yaml'
    write_profile(path, 'PID', {'arm_kp': [-1.] * 5})
    pid.node.get_parameter.return_value.value = str(path)
    with pytest.raises(ValueError):
        pid.initialize_tuning()
    assert not hasattr(pid, 'kp')
    assert not hasattr(pid, 'arm_kp')
