"""Motion startup must use an acknowledged load and the same paused clock origin."""
from types import SimpleNamespace
import pytest
from simlab.disturbance_execution import DisturbanceExecutionStart, DisturbanceAdmissionError

EXPECTED = dict(synchronized=True,space='task',wrench_frame='tool',
    dof=['fx','fy','fz','tx','ty','tz'],amplitude=[.5,.5,.5,.1,.1,.1],
    waveform='correlated_gaussian',correlation_time=2.,frequency=.1,cycles=12,seed=42)


def receivers(now=1.):
    return {c:(dict(paused=True,generation=g,dynamics_time=0.,lease_active=False,
                    lease_owner='',accepted_session='',accepted_sequence=0),now)
            for c,g in [('vehicle',3),('arm',7)]}


def status(now=1.,state='armed'):
    config=dict(execution_id='exec',execution_synchronized=True,baseline_dynamics_time=0.,
        generations=dict(vehicle=3,arm=7),initial_sequence=4,space='task',wrench_frame='tool',
        correlation_time_s=2.,frequency_hz=.1,cycles=12,seed=42,
        channels=[dict(dof=d,amplitude=a,waveform='correlated_gaussian',phase_deg=0.,delay_s=0.)
                  for d,a in zip(EXPECTED['dof'],EXPECTED['amplitude'])])
    return dict(session_id='session',state=state,configuration=config),now


def prime(rows,now=1.,paused=True):
    for component,(row,_) in list(rows.items()):
        row.update(lease_active=True,lease_owner='session',accepted_session='session',accepted_sequence=4,paused=paused)
        rows[component]=(row,now)


def begin():
    s=DisturbanceExecutionStart(expected=EXPECTED);r=receivers()
    assert s.begin('exec',0.,r,1.).origin_s==0.
    return s,r


def test_motion_stays_waiting_until_both_initial_commands_are_accepted():
    s,r=begin();assert not s.ready(None,r,1.)
    prime(r);r['arm'][0]['accepted_sequence']=3
    assert not s.ready(status(),r,1.)
    with pytest.raises(DisturbanceAdmissionError,match='before disturbance admission'):
        s.release()
    s,r=begin();prime(r);assert s.ready(status(),r,1.)
    assert s.release()==0.



def test_reset_or_lost_lease_during_release_is_a_fault():
    s,r=begin();prime(r);assert s.ready(status(),r,1.);s.release()
    r['vehicle'][0]['generation']=4
    with pytest.raises(DisturbanceAdmissionError,match='Simulator reset'):
        s.ready(status(),r,1.)
    s,r=begin();prime(r);assert s.ready(status(),r,1.);s.release()
    r['arm'][0]['lease_active']=False
    with pytest.raises(DisturbanceAdmissionError,match='lease lost'):
        s.ready(status(),r,1.)



def test_execution_clock_uses_completed_dynamics_time_not_wall_clock():
    from simlab.robot import Robot
    opted=SimpleNamespace(execution_clock='paused_reset')
    legacy=SimpleNamespace()
    assert Robot._execution_clock_time(None,opted,{'sim_time':200.,'execution_time':.015})==.015
    assert Robot._execution_clock_time(None,legacy,{'sim_time':200.,'execution_time':.015})==200.
    for value in (None,float('nan'),-1.):
        with pytest.raises(DisturbanceAdmissionError,match='native accumulated dynamics-time'):
            Robot._execution_clock_time(None,opted,{'sim_time':200.,'execution_time':value})
