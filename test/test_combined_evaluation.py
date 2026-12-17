"""Reference consistency and the clean-baseline admission gate."""
from types import SimpleNamespace
from unittest.mock import Mock
import json
from pathlib import Path
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from tools.evaluate_combined_controller import reference, run, ROOT
from simlab.dynamics_profiles import NominalModel


def test_tracking_reference_derivatives_agree_in_desired_body_coordinates():
    h = 1e-5
    for t in (0., .2, 3., 17.):
        a, b, c = [reference('tracking', t+offset) for offset in (-h, 0., h)]
        R = Rotation.from_euler('xyz', b['pose'][3:]).as_matrix()
        np.testing.assert_allclose((c['pose'][:3]-a['pose'][:3])/(2*h), R@b['body_vel'][:3], atol=1e-10)
        np.testing.assert_allclose((c['body_vel']-a['body_vel'])/(2*h), b['body_acc'], atol=1e-10)
        np.testing.assert_allclose((c['q']-a['q'])/(2*h), b['dq'], atol=1e-10)
        np.testing.assert_allclose((c['dq']-a['dq'])/(2*h), b['ddq'], atol=1e-10)
        assert b['pose'][2] > 3.  # Outside the source surface-support transition.


def test_comparison_rejects_controller_plant_equilibrium_mismatch(tmp_path):
    profile = json.loads((ROOT/'resource/dynamics_profiles/dory_alpha.json').read_text())
    allocation = np.asarray(profile['vehicle']['thrust_configuration_matrix']).reshape(6, 8)
    plant = SimpleNamespace(model=NominalModel.from_profile(profile), dt=1./150,
        allocator=np.linalg.pinv(allocation), acceleration=Mock(return_value=np.ones(10)))
    with pytest.raises(ValueError, match='equilibrium mismatch'):
        run('OursQPOASES', 'point_to_point', .1, 150, plant, None, tmp_path)
    assert not list(tmp_path.glob('*.npz'))
