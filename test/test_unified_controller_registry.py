"""Only unified OGES controllers are shipped and selectable."""
from pathlib import Path
import numpy as np
import pytest
import yaml

from simlab.controllers import DEFAULT_CONTROLLER_CLASSES
from simlab.controllers.oges_combined import OgesCombinedController
from simlab.controllers.oges_common import OgesControllerBase


def test_registry_and_profiles_expose_exactly_six_unified_variants():
    expected = {'OursQPOASES', 'OursMeanQPOASES', 'OursAwareQPOASES',
                'OursIPOPT', 'OursMeanIPOPT', 'OursAwareIPOPT'}
    names = {cls.registry_name for cls in DEFAULT_CONTROLLER_CLASSES}
    assert {name for name in names if name.startswith('Ours')} == expected
    profiles = yaml.safe_load((Path(__file__).parents[1]/'resource/controller_profiles/defaults.yaml').read_text())
    for profile in profiles['profiles'].values():
        assert {name for name in profile['controllers'] if name.startswith('Ours')} == expected
    assert not (Path(__file__).parents[1]/'simlab/controllers/oges.py').exists()
    assert 'vehicle_policy' not in OgesControllerBase.__dict__


def test_unified_vehicle_calls_require_paired_references():
    controller = OgesCombinedController.__new__(OgesCombinedController)
    with pytest.raises(ValueError, match='paired vehicle and arm references'):
        controller.vehicle_controller(np.zeros(12), np.zeros(6), np.zeros(6), np.zeros(6), .01)
