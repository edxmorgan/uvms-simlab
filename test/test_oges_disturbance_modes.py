"""Benchmark modes transport one EKF snapshot to the same Namor policies."""
from unittest.mock import Mock
import numpy as np
import pytest

pytest.importorskip('namor')

from simlab.disturbance_feedback import disturbance_state, VEHICLE_COMPONENTS, ARM_COMPONENTS
from simlab.controllers.oges_combined import (OgesCombinedController, OgesCombinedMeanController, OgesCombinedAwareController)
from namor import predict_disturbance


def snapshot(arm=False, epoch=12_000_000_345):
    components=ARM_COMPONENTS if arm else VEHICLE_COMPONENTS
    n=len(components)
    fields={'estimator_valid':1., 'estimated_disturbance.generation':2.,
        'estimated_disturbance.coordinates':2. if arm else 1.,
        'estimated_disturbance.posterior_time.sec':epoch//1_000_000_000,
        'estimated_disturbance.posterior_time.nanosec':epoch%1_000_000_000}
    for i,key in enumerate(components):fields['estimated_disturbance.'+key]=.02*(i+1)
    for i in range(n):
        for j in range(n):
            fields[f'estimated_disturbance.covariance.{i}.{j}']=.002 if i==j else .0001
            fields[f'estimated_disturbance.process_covariance.{i}.{j}']=.001 if i==j else .0001
    if arm:
        for a in 'edcb':
            fields['estimator_joint_locked.'+a]=0.
            fields['estimator_joint_at_limit.'+a]=0.
            fields['estimator_disturbance_observable.'+a]=1.
    stamp=Mock(sec=99,nanosec=0)
    return disturbance_state(fields,stamp,arm=arm)


@pytest.fixture(scope='module')
def modes():
    node=Mock();node.get_parameter.return_value.value=''
    return [cls(node,4,'robot_real_') for cls in
            (OgesCombinedController,OgesCombinedMeanController,OgesCombinedAwareController)]


def test_snapshot_preserves_epoch_and_full_covariance_density():
    for arm in (False,True):
        s=snapshot(arm)
        assert s['posterior_stamp_ns']==12_000_000_345
        assert s['stamp_ns']==99_000_000_000  # Publishing never re-dates a posterior.
        assert s['generation']==2
        assert s['process_covariance_rate'][0][1]==.0001
        assert s['covariance'][0][1]==.0001


def test_modes_use_same_defaults_but_only_aware_adds_predicted_margin(modes):
    base,mean,aware=modes
    for part in ('arm','vehicle'):
        np.testing.assert_array_equal(getattr(base,part+'_weights'),getattr(mean,part+'_weights'))
        np.testing.assert_array_equal(getattr(base,part+'_weights'),getattr(aware,part+'_weights'))
        s=snapshot(part=='arm');now=s['posterior_stamp_ns']+200_000_000
        assert base._disturbance_arguments(part,None,None)==[]
        m,L=mean._disturbance_arguments(part,s,now)
        np.testing.assert_array_equal(m,s['mean']);assert not L.any()
        m,L=aware._disturbance_arguments(part,s,now)
        expected=predict_disturbance(s['mean'],s['covariance'],estimate_time=0.,control_time=.2,
            process_covariance_rate=s['process_covariance_rate'],risk=.01)
        np.testing.assert_array_equal(m,expected.mean)
        np.testing.assert_array_equal(L,expected.uncertainty_factor)


@pytest.mark.parametrize('cls_index',[1,2])
@pytest.mark.parametrize('bad',['frame','invalid','missing_observability'])
def test_modes_reject_invalid_or_unobservable_input(modes,cls_index,bad):
    s=snapshot(True);now=s['posterior_stamp_ns']
    if bad=='frame':s['frame']=None
    if bad=='invalid':s['valid']=False
    if bad=='missing_observability':s['observable']=None
    with pytest.raises(ValueError):modes[cls_index]._disturbance_arguments('arm',s,now)


def test_only_aware_requires_process_covariance(modes):
    s=snapshot();s['process_covariance_rate']=None
    assert len(modes[1]._disturbance_arguments('vehicle',s,s['posterior_stamp_ns']))==2
    with pytest.raises(ValueError,match='process covariance'):modes[2]._disturbance_arguments('vehicle',s,s['posterior_stamp_ns'])


def test_mean_only_uses_the_normal_state_without_forecast_metadata(modes):
    s=snapshot();s.update(posterior_stamp_ns=None,generation=None,process_covariance_rate=None)
    mean,factor=modes[1]._disturbance_arguments('vehicle',s,None)
    np.testing.assert_array_equal(mean,s['mean']);assert not factor.any()


@pytest.mark.parametrize('bad',['epoch','future'])
def test_aware_requires_valid_prediction_time(modes,bad):
    s=snapshot();now=s['posterior_stamp_ns']
    if bad=='epoch':s['posterior_stamp_ns']=None
    else:now-=1
    with pytest.raises(ValueError):modes[2]._disturbance_arguments('vehicle',s,now)


def test_unified_adapter_passes_both_snapshots_to_source(modes, monkeypatch):
    from test_combined_oges import inputs, evaluate
    controller = modes[2]
    policy = Mock(wraps=controller.uvms_policy)
    monkeypatch.setattr(controller, 'uvms_policy', policy)
    vehicle, arm = snapshot(), snapshot(True)
    result = evaluate(controller, inputs(), feedback=dict(vehicle_disturbance=vehicle,
        arm_disturbance=arm, control_time_ns=vehicle['posterior_stamp_ns']))
    np.testing.assert_array_equal(policy.call_args.kwargs['disturbance_mean'],
                                  np.r_[vehicle['mean'], arm['mean']])
    assert np.isfinite(np.r_[result[0], result[1]]).all()
    expected = np.asarray(policy(**policy.call_args.kwargs)['command']).ravel()
    np.testing.assert_array_equal(np.r_[result[0], result[1]], expected)


@pytest.mark.parametrize('mode_index', [1, 2])
@pytest.mark.parametrize('mask', [
    pytest.param(1, id='one-joint'),
    pytest.param(13, id='reported-axis-e-c-b'),
    pytest.param(15, id='all-joints'),
])
def test_unobservable_arm_uses_source_nominal_law_without_stopping(modes, mode_index, mask, monkeypatch):
    base, controller = modes[0], modes[mode_index]
    snapshot_arm = snapshot(True)
    snapshot_arm['observable'] = tuple(not (mask & (1 << i)) for i in range(4))
    q = np.array([3.1, .7, .4, 2.1, .002])
    z = np.zeros(5)
    nominal = Mock(wraps=controller.arm_nominal_policy)
    aware = Mock(side_effect=AssertionError('unobservable estimate reached the compensated policy'))
    monkeypatch.setattr(controller, 'arm_nominal_policy', nominal)
    monkeypatch.setattr(controller, 'arm_policy', aware)
    monkeypatch.setattr(controller.arm_oges, 'manipulator_policy',
                        Mock(side_effect=AssertionError('policy built inside control callback')))
    feedback = dict(arm_disturbance=snapshot_arm, control_time_ns=snapshot_arm['posterior_stamp_ns'])
    actual = controller.arm_controller(q, z, q, z, z, .01, feedback=feedback)
    expected = base.arm_controller(q, z, q, z, z, .01)
    np.testing.assert_array_equal(actual, expected)
    nominal.assert_called_once()
    aware.assert_not_called()
    assert len(nominal.call_args.args) == len(base.arm_policy.name_in())
    # The vehicle remains in its selected compensated mode.
    vehicle = snapshot()
    assert len(controller._disturbance_arguments('vehicle', vehicle, vehicle['posterior_stamp_ns'])) == 2


@pytest.mark.parametrize('mode_index', [1, 2])
def test_arm_compensation_resumes_after_observability_returns(modes, mode_index, monkeypatch):
    controller = modes[mode_index]
    q = np.array([3.1, .7, .4, 2.1, .002]); z = np.zeros(5)
    s = snapshot(True)
    feedback = dict(arm_disturbance=s, control_time_ns=s['posterior_stamp_ns'])
    nominal = Mock(wraps=controller.arm_nominal_policy)
    compensated = Mock(wraps=controller.arm_policy)
    monkeypatch.setattr(controller, 'arm_nominal_policy', nominal)
    monkeypatch.setattr(controller, 'arm_policy', compensated)
    s['observable'] = (False, True, True, True)
    controller.arm_controller(q, z, q, z, z, .01, feedback=feedback)
    s['observable'] = (True,) * 4
    output = controller.arm_controller(q, z, q, z, z, .01, feedback=feedback)
    nominal.assert_called_once()
    compensated.assert_called_once()
    np.testing.assert_array_equal(compensated.call_args.args[-2], s['mean'])
    assert np.isfinite(output).all()
