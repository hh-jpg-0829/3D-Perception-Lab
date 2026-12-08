"""Causal planar radar motion for historical observations in the anchor ego frame."""
from dataclasses import dataclass

import numpy as np

from .mini_geometry import GRID, cells


@dataclass(frozen=True)
class MotionPrior:
    motion_xy: np.ndarray                 # [T,2,H,W] compensated velocity (m/s); source grid
    motion_confidence: np.ndarray         # [T,1,H,W] uncalibrated proximity and support, 0..1
    motion_valid_mask: np.ndarray         # [T,1,H,W] source cell with at least one associated return
    dynamic_candidate_mask: np.ndarray    # [T,1,H,W] selected moving historical source cells
    timestamp_delta: np.ndarray           # [T] actual age of historical LiDAR, in seconds
    warped_historical_features: np.ndarray  # [T,3,H,W] log-count, mean z metres, mean reflectance
    point_records: tuple                  # per-sweep causal lineage, in chronological order

    def for_transformer(self):
        """Four causal slots; the anchor has no historical displacement feature of its own."""
        h,w = GRID.shape
        x = np.zeros((4,5,h,w),np.float32)
        valid = np.zeros((4,1,h,w),bool)
        warped = np.zeros((4,3,h,w),np.float32)
        x[:3,:2] = self.motion_xy
        x[:3,2:3] = self.motion_valid_mask
        x[:3,3:4] = self.motion_confidence
        x[:3,4] = self.timestamp_delta[:,None,None] * self.motion_valid_mask[:,0]
        valid[:3] = self.motion_valid_mask
        warped[:3] = self.warped_historical_features
        return {"motion_prior":x,"motion_valid":valid,"warped_history":warped}


class MotionPriorInterface:
    """Summarize V5-approved associations. This interface never needs current hidden/future points."""

    def __call__(self, history, anchor_us, *, mode="gated", seed=20261207):
        modes = ("gated","zero","shuffle","radar_off","prior_off")
        if mode not in modes or len(history)!=3:
            raise ValueError("Expected three historical scans and a registered motion intervention")
        ordered = tuple(reversed(history))  # producer passes -2, -4, -6; BEV axis is -6, -4, -2
        if len({s.token for s in ordered})!=3:
            raise ValueError("Duplicate historical scan")
        times = [s.timestamp_us for s in ordered]
        if not times[0] < times[1] < times[2] < anchor_us:
            raise ValueError("Historical LiDAR times must strictly precede the anchor")
        if mode not in ("radar_off","prior_off") and any(s.radar_us is None or s.radar_us>s.timestamp_us for s in ordered):
            raise ValueError("Future or missing radar timestamp")
        h,w = GRID.shape
        motion, confidence = np.zeros((3,2,h,w),np.float32), np.zeros((3,1,h,w),np.float32)
        valid_grid, dynamic_grid = np.zeros((3,1,h,w),bool), np.zeros((3,1,h,w),bool)
        features = np.zeros((3,3,h,w),np.float32)
        ages = (anchor_us-np.asarray(times,dtype=np.int64)).astype(np.float64)*1e-6
        vectors = {}
        records = []
        for j,s in enumerate(ordered):
            xyzi = np.asarray(s.xyzi)
            radar_ids, raw_vel, distance = np.asarray(s.radar_row),np.asarray(s.velocity_xy),np.asarray(s.association_m)
            n = len(xyzi)
            if (xyzi.shape!=(n,4) or radar_ids.shape!=(n,) or radar_ids.dtype.kind not in "iu"
                    or raw_vel.shape!=(n,2) or distance.shape!=(n,) or not np.isfinite(xyzi).all()
                    or not np.isfinite(raw_vel).all() or (radar_ids < -1).any()):
                raise ValueError("Invalid historical point-motion fields")
            ids,ij = cells(xyzi[:,:3])
            accepted = radar_ids[ids]>=0
            accepted_dist = distance[ids[accepted]]
            if (not np.isfinite(accepted_dist).all() or (accepted_dist<0).any() or (accepted_dist>1.5+1e-7).any()):
                raise ValueError("Association outside the frozen physical distance gate")
            keep = accepted if mode not in ("radar_off","prior_off") else np.zeros_like(accepted)
            native = radar_ids[ids].astype(np.int64,copy=True)
            native[~keep] = -1
            original = raw_vel[ids].copy()
            original[~keep] = 0.
            for r in np.unique(native[keep]):
                value = original[np.flatnonzero(native==r)[0]]
                key = (s.radar_token,int(r))
                if key in vectors and not np.allclose(vectors[key],value,rtol=0,atol=1e-6):
                    raise ValueError("One radar detection has inconsistent anchor-frame velocity")
                vectors[key] = value
            records.append(dict(lidar_token=s.token,radar_token=s.radar_token,source_row=ids,
                    lidar_us=s.timestamp_us,radar_us=s.radar_us,
                    radar_lidar_age_s=None if s.radar_us is None else (s.timestamp_us-s.radar_us)*1e-6,
                    age_s=ages[j],raw_xyzi=xyzi[ids],
                    raw_radar_row=native,association_m=np.where(keep,distance[ids],np.nan),
                    motion_valid=keep,measured_velocity_xy=original,source_ij=ij))
        keys = sorted(vectors)
        perm = np.random.default_rng(seed).permutation(len(keys))
        shuffled = {key:vectors[keys[k]] for key,k in zip(keys,perm,strict=True)} if mode=="shuffle" else {}
        for j,r in enumerate(records):
            ids, keep = r["raw_radar_row"],r["motion_valid"]
            vel = r["measured_velocity_xy"].copy()
            if mode=="shuffle":
                for k in np.unique(ids[keep]):
                    vel[ids==k] = shuffled[r["radar_token"],int(k)]
            elif mode=="zero":
                vel.fill(0.)
            xyz = r["raw_xyzi"][:,:3].copy()
            xyz[:,:2] += vel*ages[j]
            r.update(applied_velocity_xy=vel,warped_xyz=xyz)
            if mode=="prior_off":
                continue
            q = np.ravel_multi_index(r["source_ij"].T,(h,w))
            count = np.bincount(q,minlength=h*w)
            supported = np.bincount(q[keep],minlength=h*w)
            for axis in range(2):
                numerator = np.bincount(q[keep],weights=vel[keep,axis],minlength=h*w)
                motion[j,axis] = (numerator/np.maximum(supported,1)).reshape(h,w)
            # An association contributes linear distance support in [0,1]; unmatched LiDAR
            # points in a source cell lower its confidence. This is not a probability.
            coverage = np.bincount(q[keep],weights=np.clip(1-r["association_m"][keep]/1.5,0,1),minlength=h*w)
            confidence[j,0] = (coverage/np.maximum(count,1)).reshape(h,w)
            valid_grid[j,0] = (supported>0).reshape(h,w)
            dynamic = keep & (np.linalg.norm(vel,axis=1)>0)
            dynamic_grid[j,0] = (np.bincount(q[dynamic],minlength=h*w)>0).reshape(h,w)
            projected,ij = cells(xyz)
            dst = np.ravel_multi_index(ij.T,(h,w))
            total = np.bincount(dst,minlength=h*w)
            features[j,0] = np.log1p(total).reshape(h,w)
            for c,val in enumerate((xyz[projected,2],r["raw_xyzi"][projected,3]),1):
                acc = np.bincount(dst,weights=val,minlength=h*w)
                features[j,c] = (acc/np.maximum(total,1)).reshape(h,w)
        if mode=="prior_off":
            ages = np.zeros_like(ages)
        return MotionPrior(motion,confidence,valid_grid,dynamic_grid,ages.astype(np.float32),features,tuple(records))
