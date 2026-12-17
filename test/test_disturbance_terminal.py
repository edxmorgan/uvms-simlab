"""Endpoint counters require native completed-step brackets before finalization."""
from concurrent.futures import Future
import json
from types import SimpleNamespace
from simlab.disturbance_terminal import COLUMNS, TerminalCounterDrain


def snapshot(component='vehicle',generation=3,times=(.99,1.,1.01),power=-2.):
    return dict(schema='simlab.disturbance_terminal_snapshot.v1',component=component,
        generation=generation,latest_step=101,capacity=256,columns=list(COLUMNS),
        rows=[[t,.01,power,abs(power),power*t,abs(power)*t] for t in times])


def ready(data):
    f=Future();f.set_result(SimpleNamespace(success=True,message=json.dumps(data)));return f



def test_asynchronous_drain_waits_for_both_and_retries_only_not_yet_reached_end():
    pending=Future();calls=[]
    def request(component):
        calls.append(component)
        if component=='vehicle':return ready(snapshot())
        return pending
    drain=TerminalCounterDrain({'vehicle':3,'arm':3},1.005,request,now=lambda:0.)
    assert not drain.poll() and calls==['vehicle','arm']
    assert not drain.poll() and calls==['vehicle','arm']  # Never issue duplicate in-flight RPCs.
    pending.set_result(SimpleNamespace(success=True,message=json.dumps(snapshot('arm',times=(.97,.98)))))
    assert not drain.poll()
    drain.request=lambda component:ready(snapshot(component))
    assert drain.poll() and set(drain.snapshots)=={'vehicle','arm'}
    assert drain.poll()
