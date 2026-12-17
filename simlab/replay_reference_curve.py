"""Prebuilt C2 replay references with derivatives evaluated from one curve.

Construction happens once on profile load. Evaluation is bounded-memory and
uses body twist/derivative conventions of the controller contract.
"""
import numpy as np
from scipy.interpolate import make_interp_spline
from scipy.spatial.transform import Rotation, RotationSpline


class ReplayReferenceCurve:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            t=np.asarray(data['time_sec']);position=np.asarray(data['position_ned'])
            joints=np.asarray(data['joint_position']);quat=np.asarray(data['quaternion_xyzw'])
        if (t.ndim!=1 or len(t)<6 or np.any(np.diff(t)<=0)
                or position.shape!=(len(t),3) or joints.shape!=(len(t),5)
                or quat.shape!=(len(t),4)
                or not all(np.isfinite(a).all() for a in (t,position,joints,quat))
                or np.any(np.linalg.norm(quat,axis=1)<1e-9)):
            raise ValueError('Invalid continuous replay reference')
        self.start,self.end=float(t[0]),float(t[-1])
        def spline(y):
            zero=np.zeros(y.shape[1])
            return make_interp_spline(t,y,k=5,bc_type=([(1,zero),(2,zero)],[(1,zero),(2,zero)]))
        self.position=spline(position);self.joints=spline(joints)
        self.rotation=RotationSpline(t,Rotation.from_quat(quat))

    def sample(self,time_sec):
        t=float(np.clip(time_sec,self.start,self.end))
        rotation=self.rotation(t)
        omega=np.asarray(self.rotation(t,1))
        body_v=rotation.inv().apply(self.position(t,1))
        body_a=rotation.inv().apply(self.position(t,2))-np.cross(omega,body_v)
        pose=np.r_[self.position(t),rotation.as_euler('xyz')]
        velocity=np.r_[body_v,omega]
        acceleration=np.r_[body_a,self.rotation(t,2)]
        return pose,velocity,acceleration,self.joints(t),self.joints(t,1),self.joints(t,2)
