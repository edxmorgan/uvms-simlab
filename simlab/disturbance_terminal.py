"""Drain exact completed-step injection counters before an owned MCAP closes.

The live 20 Hz receiver heartbeat is not authoritative endpoint support. The
native bounded snapshot contains completed dynamics steps at their physical
clock times; an endpoint must be bracketed, never extrapolated.
"""
import json
import math
import time

COLUMNS = ['dynamics_time','step_duration','injected_power_signed','injected_power_abs',
           'injected_work_signed','injected_work_abs']


class TerminalCounterError(RuntimeError):
    pass


def validate_snapshot(data, component, generation, endpoint):
    """Return False only for a valid snapshot that has not reached the endpoint."""
    if (data.get('schema') != 'simlab.disturbance_terminal_snapshot.v1'
            or data.get('component') != component or data.get('generation') != generation):
        raise TerminalCounterError('Terminal counter snapshot identity/reset generation mismatch')
    if data.get('columns') != COLUMNS or data.get('capacity') != 256:
        raise TerminalCounterError('Unknown terminal counter snapshot layout')
    rows = data.get('rows')
    if not isinstance(rows,list) or len(rows)>256:
        raise TerminalCounterError('Invalid bounded terminal counter rows')
    previous = None
    for row in rows:
        if (not isinstance(row,list) or len(row)!=len(COLUMNS)
                or any(isinstance(v,bool) or not isinstance(v,(float,int)) or not math.isfinite(v) for v in row)
                or row[0] < 0 or row[1] <= 0 or row[3] < 0 or row[5] < 0):
            raise TerminalCounterError('Invalid completed-step terminal counter values')
        if previous is not None:
            dt = row[0]-previous[0]
            if dt<=0 or not math.isclose(dt,row[1],rel_tol=1e-8,abs_tol=1e-9):
                raise TerminalCounterError('Non-contiguous completed-step terminal counter clock')
            if not math.isclose(row[4]-previous[4],row[2]*row[1],rel_tol=1e-7,abs_tol=1e-9):
                raise TerminalCounterError('Signed injected work does not match native step accumulation')
            if not math.isclose(row[5]-previous[5],row[3]*row[1],rel_tol=1e-7,abs_tol=1e-9):
                raise TerminalCounterError('Absolute injected work does not match native step accumulation')
        previous=row
    if not rows or rows[-1][0]<endpoint:
        return False
    if rows[0][0]>endpoint:
        raise TerminalCounterError('Endpoint left the native counter ring before it was captured')
    return True


class TerminalCounterDrain:
    """Nonblocking two-component admission; request is an injected async client."""
    def __init__(self, generations, endpoint, request, *, timeout_s=2., now=time.monotonic):
        if set(generations)!={'vehicle','arm'} or not math.isfinite(endpoint) or endpoint<0:
            raise ValueError('Terminal drain needs both reset generations and a finite endpoint')
        self.generations=dict(generations);self.endpoint=float(endpoint);self.request=request
        self.now=now;self.deadline=now()+timeout_s;self.pending={};self.snapshots={}

    def poll(self):
        if len(self.snapshots)==2:
            return True
        if self.now()>self.deadline:
            raise TerminalCounterError('Timed out draining native completed-step endpoint counters')
        for component in ('vehicle','arm'):
            if component in self.snapshots:
                continue
            future=self.pending.get(component)
            if future is None:
                future=self.request(component)
                if future is None:
                    continue
                self.pending[component]=future
            if not future.done():
                continue
            self.pending.pop(component)
            response=future.result()
            if response is None or not response.success:
                raise TerminalCounterError('Native terminal counter snapshot request failed')
            try:
                data=json.loads(response.message)
            except (TypeError,ValueError) as error:
                raise TerminalCounterError('Malformed native terminal counter snapshot') from error
            if validate_snapshot(data,component,self.generations[component],self.endpoint):
                self.snapshots[component]=data
        return len(self.snapshots)==2

    def close(self):
        for future in self.pending.values():
            if not future.done():
                future.cancel()
        self.pending.clear()


class DisturbanceTerminalDrain:
    def __init__(self,node,prefix,generations,endpoint):
        from std_srvs.srv import Trigger
        self.node=node
        self.clients={c:node.create_client(Trigger,f'/{prefix}/disturbance/{c}/snapshot')
                      for c in ('vehicle','arm')}
        def request(component):
            client=self.clients[component]
            return client.call_async(Trigger.Request()) if client.service_is_ready() else None
        self.drain=TerminalCounterDrain(generations,endpoint,request)
        self.recorded=False

    @property
    def snapshots(self):
        return self.drain.snapshots

    def poll(self):
        return self.drain.poll()

    def close(self):
        self.drain.close()
        for client in self.clients.values():
            self.node.destroy_client(client)
