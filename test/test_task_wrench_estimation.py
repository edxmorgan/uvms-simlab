"""Equivalent-wrench inference, observability and invalid-data regression tests."""
from pathlib import Path

import numpy as np

from simlab.motion_planning.kinematics.forward.tool_wrench import ToolWrenchMapper
from simlab.task_wrench_estimation import infer_wrench
from simlab.controller_profiles import ARM_DEFAULTS


def mapper():
    return ToolWrenchMapper(Path(__file__).parents[1]/'resource',
                            ARM_DEFAULTS.base_T0_new, ARM_DEFAULTS.tipOffset)



def test_recovery_frames_and_covariance():
    model = mapper()
    rng = np.random.default_rng(730)
    for _ in range(30):
        q, wrench = rng.uniform(.2, 2.5, 4), rng.normal(size=6)
        tau = model.map(q, wrench)
        variance = rng.uniform(.01, .1, 10)
        result = infer_wrench(model, q, tau, np.diag(variance))
        assert result['valid'] and result['rank'] == 6
        np.testing.assert_allclose(result['wrench'], wrench, atol=1e-12)
        np.testing.assert_allclose(result['residual'], 0., atol=1e-12)
        assert np.linalg.eigvalsh(result['covariance']).min() > 0.
        # Independent normal-equation check (production uses more stable SVD).
        a = np.column_stack([model.map(q, e) for e in np.eye(6)])
        np.testing.assert_allclose(result['covariance'],
            np.linalg.inv(a.T @ np.diag(1./variance) @ a), atol=1e-12)
