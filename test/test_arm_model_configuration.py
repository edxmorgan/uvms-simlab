"""Generated arm geometry is shared by controllers, FK/IK and workspace screening."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest
from simlab import controller_profiles as profiles


@pytest.fixture
def resources(monkeypatch):
    root = Path(__file__).parents[1] / 'resource'
    monkeypatch.setattr(profiles, 'get_package_share_directory', lambda _: str(root))
    defaults_loader, model_loader = profiles._defaults, profiles._arm_model
    defaults_loader.cache_clear()
    model_loader.cache_clear()
    yield root
    defaults_loader.cache_clear()
    model_loader.cache_clear()


@pytest.mark.parametrize('prefix', ['robot_1_', 'robot_real_'])
def test_profiles_consume_generated_geometry_and_pack_mount(resources, prefix):
    model = profiles.arm_model_configuration()
    arm, _ = profiles.select_controller_defaults(prefix)
    np.testing.assert_array_equal(arm.base_T0_new, model['base_pose'])
    np.testing.assert_array_equal(arm.tipOffset, model['tip_offset'])
    np.testing.assert_array_equal(arm.sim_p[63:69], model['base_pose'])
    assert len(arm.sim_p) == 75
    assert not {'base_T0_new', 'tipOffset', 'sim_p'} & profiles._defaults()['common']['arm'].keys()
    # A tuner's/controller's local edits cannot mutate another instance or the export.
    arm.base_T0_new[:] = 99.
    arm.tipOffset[:] = 99.
    arm.sim_p[:] = 99.
    model['base_pose'][0] = 99.
    other, _ = profiles.select_controller_defaults(prefix)
    canonical = profiles.arm_model_configuration()
    np.testing.assert_array_equal(other.base_T0_new, canonical['base_pose'])
    np.testing.assert_array_equal(other.sim_p[63:69], canonical['base_pose'])
    np.testing.assert_array_equal(other.tipOffset, canonical['tip_offset'])


def test_profile_cannot_reintroduce_geometry_override(resources, monkeypatch):
    data = copy.deepcopy(profiles._defaults())
    data['profiles']['real']['arm']['tipOffset'] = [0.]*6
    monkeypatch.setattr(profiles, '_defaults', lambda: data)
    with pytest.raises(ValueError, match='generated model'):
        profiles.select_controller_defaults('robot_real_')


def test_mixed_workspace_export_rejected(resources, monkeypatch, tmp_path):
    directory = tmp_path/'model_functions/arm'
    directory.mkdir(parents=True)
    metadata = json.loads((resources/'model_functions/arm/workspace.json').read_text())
    (directory/'workspace.json').write_text(json.dumps(metadata))
    (directory/'workspace.npy').write_bytes(b'old or mismatched point cloud')
    monkeypatch.setattr(profiles, 'get_package_share_directory', lambda _: str(tmp_path))
    with pytest.raises(ValueError, match='points/configuration mismatch'):
        profiles.arm_model_configuration()
