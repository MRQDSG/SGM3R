from dataclasses import dataclass
from typing import Optional
import numpy as np
from .b_holdout import HeldOutMatches

@dataclass
class QueryResult:
    frame: int
    map_version: int
    map_max_frame: int
    success: bool
    T_P_depth: Optional[np.ndarray] = None
    inlier_pixels: Optional[np.ndarray] = None
    reason: str = ''
    seconds: float = 0.
    num_correspondences: int = 0
    num_inliers: int = 0
    reference_images: int = 0
    reference_fallback: bool = False
    held_out: Optional[HeldOutMatches] = None
    holdout_reason: Optional[str] = None
    num_held_out: int = 0
    pnp_calls: int = 0
    split_seconds: float = 0.
    align_seconds: float = 0.
    reference_retry_skipped: bool = False
    sparse_depth: Optional[np.ndarray] = None

    def holdout_metadata(self):
        return dict(reason=self.holdout_reason, matches=self.num_held_out,
                    correspondences=self.num_correspondences, inliers=self.num_inliers,
                    pnp_calls=self.pnp_calls, reference_retry_skipped=self.reference_retry_skipped,
                    split_seconds=self.split_seconds, align_seconds=self.align_seconds)

    def validate(self, M):
        assert self.map_max_frame < self.frame, 'query consumed current/future map frame'
        if self.success:
            assert self.T_P_depth is not None and self.T_P_depth.shape == (4,4)
            assert np.isfinite(self.T_P_depth).all()
            assert np.allclose(self.T_P_depth[:3,:3].T @ self.T_P_depth[:3,:3],np.eye(3),atol=1e-6)
            assert self.inlier_pixels is not None and len(self.inlier_pixels)>=M
            assert np.isfinite(self.inlier_pixels).all()

class QueryScheduler:
    def __init__(self, policy, M, retry=8, fixed_interval=40):
        assert policy in ('Fixed40','Adaptive') and M>0
        self.policy=policy;self.M=M;self.retry=retry;self.fixed_interval=fixed_interval
        self.ready_at=None;self.t0=None;self.last_attempt=None;self.pending=False

    def ready(self, r):
        if self.ready_at is None:self.ready_at=r

    def decide(self, t, tracked_count=0):
        if self.ready_at is None or t<=self.ready_at:return False,'waiting_map_scale'
        if self.t0 is None:
            due=self.last_attempt is None or t-self.last_attempt>=self.retry
            return due,'startup_first' if self.last_attempt is None else 'startup_retry' if due else 'startup_cooldown'
        if self.policy=='Fixed40':
            due=(t-self.t0)%self.fixed_interval==0
            return due,'fixed40' if due else 'native_between_fixed_queries'
        if tracked_count<self.M:self.pending=True
        if self.pending:
            due=t-self.last_attempt>=self.retry
            return due,'track_below_M' if due else 'pending_cooldown'
        return False,'tracking_sufficient'

    def accept(self,result):
        assert self.last_attempt is None or result.frame>self.last_attempt
        self.last_attempt=result.frame
        if result.success:
            if self.t0 is None:self.t0=result.frame
            self.pending=False
        elif self.t0 is not None and self.policy=='Adaptive':self.pending=True

class LKTracker:
    def __init__(self,window=21,levels=3):
        self.points=np.empty((0,2),np.float32);self.previous=None;self.window=window;self.levels=levels
    def advance(self,gray):
        import cv2
        if self.previous is not None and len(self.points):
            p,status,_=cv2.calcOpticalFlowPyrLK(self.previous,gray,self.points.reshape(-1,1,2),None,winSize=(self.window,self.window),maxLevel=self.levels,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01))
            if p is None or status is None:self.points=np.empty((0,2),np.float32)
            else:
                p=p.reshape(-1,2);h,w=gray.shape;valid=status.ravel().astype(bool)&np.isfinite(p).all(1)&(p[:,0]>=0)&(p[:,0]<w)&(p[:,1]>=0)&(p[:,1]<h);self.points=p[valid].astype(np.float32)
        self.previous=gray.copy();return len(self.points)
    def reset(self,gray,pixels):
        p=np.asarray(pixels,np.float32).reshape(-1,2);h,w=gray.shape;assert (np.isfinite(p).all(1)&(p[:,0]>=0)&(p[:,0]<w)&(p[:,1]>=0)&(p[:,1]<h)).all()
        self.points=p.copy();self.previous=gray.copy()
