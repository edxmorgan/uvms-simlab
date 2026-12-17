"""Pure receiver checks for an execution-aligned disturbance start."""
import math


def paused_origin(states):
    """A shared origin exists only after both reset receivers are paused."""
    if set(states) != {'vehicle', 'arm'} or not all(s.paused for s in states.values()):
        raise ValueError('Synchronized injection requires both receivers paused after reset')
    clocks = [float(s.dynamics_time) for s in states.values()]
    if not all(math.isfinite(t) and t>=0 for t in clocks) or abs(clocks[0]-clocks[1])>1e-9:
        raise ValueError('Paused receiver dynamics clocks do not agree')
    return float(states['vehicle'].dynamics_time)


def initial_command_accepted(states, session, sequence, generations, baseline):
    if sequence is None or sequence<=0:
        return False
    if paused_origin(states) != baseline:
        raise ValueError('Dynamics advanced before synchronized injection was armed')
    for component, state in states.items():
        if state.generation != generations[component]:
            raise ValueError('Receiver reset during synchronized arming')
        if not (state.lease_active and state.lease_owner == session
                and state.accepted_session == session and state.accepted_sequence >= sequence):
            return False
    return True


def waveform_time(elapsed, synchronized):
    return float(elapsed) if synchronized else float(elapsed)-2.
