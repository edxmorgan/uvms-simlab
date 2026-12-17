from types import SimpleNamespace as NS
from unittest.mock import Mock
import json
import pytest
import numpy as np
from simlab.controllers.cmd_replay import CmdReplayController
from simlab.uvms_backend import UVMSBackendCore as Backend
from simlab.interactive_control import InteractiveControlsNode as UI
from interactive_markers.menu_handler import MenuHandler as Menu


def controller():
    node=Mock()
    values={'cmd_replay_profile':'','cmd_replay_enabled':False,'cmd_replay_max_sim_time_step_sec':1.}
    node.get_parameter.side_effect=lambda key:NS(value=values[key])
    return CmdReplayController(node,robot_prefix='robot_1_')


def test_recording_choice_survives_profile_switches(tmp_path):
    c=controller();c.profiles_root=tmp_path
    for name in ('one','two'):
        folder=tmp_path/name;folder.mkdir()
        (folder/'commands.csv').write_text('time_sec\n0\n1\n')
        (folder/'replay.json').write_text(json.dumps(dict(reset={'robot_dynamics_profile':'dory_alpha'},
            recording={'enabled':False},subsystem_mode={'vehicle':'zero_command','manipulator':'zero_command'})))
    assert c.load_profile('one')
    assert not c.recording_enabled()
    c.set_recording_enabled(True)
    assert c.load_profile('two') and c.recording_enabled()
    assert c.configuration_snapshot()['parameters']['recording_config']['enabled']
    c.set_recording_enabled(False)
    assert c.load_profile('one') and not c.recording_enabled()


@pytest.mark.parametrize('status,accepted',[('stopped',True),('complete',True),('running',False),('resetting',False),('armed',False)])
def test_backend_recording_setting_preserves_active_session(status,accepted):
    c=Mock();c.playback_status.return_value=status
    robot=NS(prefix='r_');backend=Backend.__new__(Backend)
    backend._cmd_replay_controller=lambda _:c
    backend._notify_state_changed=Mock()
    ok,_=backend.set_replay_recording(robot,True)
    assert ok is accepted
    if accepted:c.set_recording_enabled.assert_called_once_with(True)
    else:c.set_recording_enabled.assert_not_called()


def test_checkbox_uses_backend_setting_and_reflects_rejection():
    c=controller();robot=NS(prefix='r_')
    backend=Backend.__new__(Backend);backend.robot_selected=robot
    backend._cmd_replay_controller=lambda _:c;backend._notify_state_changed=Mock()
    menu=Menu();handle=menu.insert('Record Replay (MCAP)')
    ui=NS(uvms_backend=backend,menu_handler=menu,replay_recording_handle=handle,
          server=Mock(),get_logger=lambda:Mock())
    ui._refresh_replay_recording_menu=lambda:UI._refresh_replay_recording_menu(ui)
    UI.toggle_replay_recording(ui,NS())
    assert c.recording_enabled() and menu.getCheckState(handle)==Menu.CHECKED
    c.times_sec=np.array([0.,1.]);c.duration_sec=2.
    c.enabled=True
    UI.toggle_replay_recording(ui,NS())
    assert c.recording_enabled() and menu.getCheckState(handle)==Menu.CHECKED
    c.enabled=False
    UI.toggle_replay_recording(ui,NS())
    assert not c.recording_enabled() and menu.getCheckState(handle)==Menu.UNCHECKED
