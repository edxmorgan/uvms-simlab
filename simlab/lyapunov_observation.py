"""Observed interval decrease from V samples, without estimator acceleration."""
import numpy as np


def observed_intervals(time_sec,lyapunov,requested,valid_interval=None):
    t=np.asarray(time_sec,dtype=float);v=np.asarray(lyapunov,dtype=float);w=np.asarray(requested,dtype=float)
    if (t.ndim!=1 or len(t)<2 or v.shape!=(len(t),2) or w.shape!=v.shape
            or not all(np.isfinite(x).all() for x in (t,v,w))):
        raise ValueError('Expected finite time, two Lyapunov values and two requests per sample')
    dt=np.diff(t)
    valid=(dt>0)&(dt<=.5)
    if valid_interval is not None:
        supplied=np.asarray(valid_interval,dtype=bool)
        if supplied.shape!=valid.shape:raise ValueError('Interval validity shape mismatch')
        valid&=supplied
    change=np.diff(v,axis=0)
    integrated_request=.5*(w[:-1]+w[1:])*dt[:,None]
    mean_rate=np.divide(change,dt[:,None],out=np.full_like(change,np.nan),where=dt[:,None]>0)
    deficit=change+integrated_request
    return dict(valid=valid,dt=dt,change=change,integrated_request=integrated_request,
        mean_rate=mean_rate,deficit=deficit,
        fraction_met=np.sum((deficit[valid]<=1e-7*dt[valid,None])*dt[valid,None],axis=0)/dt[valid].sum(),
        observed_change=change[valid].sum(axis=0),
        integrated_mean_rate=np.sum(mean_rate[valid]*dt[valid,None],axis=0))
