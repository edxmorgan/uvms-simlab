from copy import deepcopy
from types import SimpleNamespace
import pytest
from simlab.disturbance_start_contract import paused_origin, initial_command_accepted, waveform_time


def receivers():
    return {c:SimpleNamespace(paused=True, dynamics_time=0., generation=3,
        lease_active=True, lease_owner='session', accepted_session='session',
        accepted_sequence=5, applied_sequence=0, applied_session='')
        for c in ('vehicle','arm')}


def test_prime_is_acknowledged_without_claiming_application():
    states=receivers()
    assert initial_command_accepted(states,'session',5,{'vehicle':3,'arm':3},0.)
    assert all(s.applied_sequence==0 and s.applied_session=='' for s in states.values())


@pytest.mark.parametrize('field,value', [('paused',False),('dynamics_time',float('nan')),
    ('dynamics_time',-.1),('dynamics_time',.005)])
def test_no_common_paused_clock_blocks_start(field,value):
    states=receivers();setattr(states['vehicle'],field,value)
    with pytest.raises(ValueError):paused_origin(states)


@pytest.mark.parametrize('field,value', [('accepted_sequence',4),('accepted_session','old'),
    ('lease_owner','other'),('lease_active',False)])
def test_both_initial_acknowledgements_required(field,value):
    states=receivers();setattr(states['arm'],field,value)
    assert not initial_command_accepted(states,'session',5,{'vehicle':3,'arm':3},0.)


def test_reset_and_early_motion_fail_closed():
    states=receivers();states['arm'].generation+=1
    with pytest.raises(ValueError):initial_command_accepted(states,'session',5,{'vehicle':3,'arm':3},0.)
    states=receivers()
    for state in states.values():state.dynamics_time=.005
    with pytest.raises(ValueError):initial_command_accepted(states,'session',5,{'vehicle':3,'arm':3},0.)


def test_synchronized_clock_has_no_startup_prelude():
    assert waveform_time(0.,True)==0.
    assert waveform_time(0.,False)==-2.
    assert waveform_time(114.713,True)==114.713
