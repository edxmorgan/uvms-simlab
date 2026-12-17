"""Structural ablations retain independent telemetry and physical model terms."""
import json
from unittest.mock import Mock
import numpy as np
import pytest
from test_controller_execution_repair import controller
from test_combined_oges import inputs, evaluate
from simlab.lyapunov_diagnostics import LyapunovRecorder


def test_damping_ablation_retains_physical_drag_and_constraints():
    c=controller(); a=inputs(); evaluate(c,a)
    before=c.last_evaluation['inputs']; minimum=c.last_diagnostics['minimum_violation'].copy()
    c.apply_gains({'damping_correction_scale':0.}); evaluate(c,a)
    after=c.last_evaluation['inputs']
    np.testing.assert_array_equal(before['modeled_effort'],after['modeled_effort'])
    assert not after['vehicle_damping'].any()
    np.testing.assert_allclose(c.last_diagnostics['minimum_violation'],minimum,atol=1e-8)
    assert np.all(c.last_diagnostics['decrease_residual']<=minimum+1e-7)


@pytest.mark.parametrize('gains',[{'sum_decrease':.5},{'weighted_selection':2.},
    {'relaxation_weight':0.},{'sum_decrease':1.,'weighted_selection':1.},
    {'weighted_selection':1.,'power_penalty':-1.}])
def test_invalid_modes_are_atomic(gains):
    c=controller(); before=c.configuration_snapshot(); policy=c.uvms_policy
    with pytest.raises(ValueError):c.apply_gains(gains)
    assert c.configuration_snapshot()==before and c.uvms_policy is policy


@pytest.mark.parametrize('gains,conditions,optimization',[
    ({'sum_decrease':1.},1,'lexicographic'),
    ({'weighted_selection':1.,'relaxation_weight':10.},2,'weighted')])
def test_alternate_formulation_telemetry_is_explicit(gains,conditions,optimization):
    c=controller(); default=c.uvms_policy;c.apply_gains(gains);evaluate(c,inputs())
    node=Mock();node.create_publisher.side_effect=[Mock(),Mock()]
    recorder=LyapunovRecorder(node,'robot_1_')
    for i in range(2):
        recorder.publish(c,c.last_evaluation,control_stamp_ns=i,feedback_stamp_ns=i,
            command_stamp_ns=i,interval_sec=.01)
    assert recorder.configuration_publisher.publish.call_count==1
    config=json.loads(recorder.configuration_publisher.publish.call_args.args[0].data)
    msg=recorder.publisher.publish.call_args.args[0]
    assert config['schema_version']==msg.schema_version==2
    assert config['condition_count']==conditions and config['component_count']==2
    assert config['optimization']==optimization
    assert len(msg.lyapunov)==2 and len(msg.minimum_relaxation)==conditions
    if conditions==1:
        expected=sum(msg.predicted_derivative)+sum(msg.requested_decrease)+msg.uncertainty_margin[0]
        assert msg.decrease_residual[0]==pytest.approx(expected,abs=1e-7)
    c.apply_gains({'sum_decrease':0.,'weighted_selection':0.})
    assert c.uvms_policy is default
