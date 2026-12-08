"""Attach measured historical times and a source-traceable T3 prior to the Full sample."""
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from perception_lab.world_model.full_training_data import FullDataset
from perception_lab.world_model.v24_model import GROUPS


class TransformerDataset:
    def __init__(self,data_root,manifest_path,split,cache_root,group,seed,kernel=None,mode="gated"):
        base=FullDataset(data_root,manifest_path,split,cache_root,"M1" if group=="T1" else "M7",seed,kernel=kernel)
        self._configure(base,group,mode)

    @classmethod
    def from_base(cls,dataset,group,intervention="clean"):
        adapter=cls.__new__(cls)
        adapter._configure(dataset,group,intervention)
        return adapter

    def _configure(self,base,group,mode):
        import copy
        if group not in GROUPS:
            raise ValueError("Expected T1/T2/T3")
        mode={"velocity_zero":"zero","velocity_shuffle":"shuffle"}.get(mode,mode)
        if mode not in ("gated","clean","prior_off","radar_off","camera_off","zero","shuffle"):
            raise ValueError("Invalid radar intervention")
        if group!="T3" and mode not in ("clean","gated"):
            raise ValueError("Use T3 for physical prior interventions")
        self.group=group
        self.mode="gated" if mode=="clean" else mode
        self.seed=base.seed
        self.base=copy.copy(base)
        self.base.group="M1" if group=="T1" else "M7"

    def __getattr__(self,name):
        # A spawn worker may inspect attributes before unpickling the wrapped dataset.
        if "base" not in self.__dict__:
            raise AttributeError(name)
        return getattr(self.base,name)

    def __len__(self):
        return len(self.base)

    def observation(self,row,*,damaged=False):
        if self.group=="T3":
            from v23_full_motion_prior import t3_observation
            obs=t3_observation(self.base,row,damaged=damaged,mode=self.mode,seed=self.seed)
            if self.mode=="radar_off":
                # The physical-only control retains static LiDAR features. For
                # T3, radar-off explicitly disables the entire extra adapter.
                for name in ("motion_prior","motion_valid","warped_history"):
                    obs[name].fill(0)
        else:
            obs=self.base.observation(row,damaged=damaged)
        timestamps=np.asarray([r["lidar_us"] for r in row["history"]],dtype=np.int64)
        if len(timestamps)!=4 or timestamps[-1]!=row["anchor_us"] or not np.all(np.diff(timestamps)>0):
            raise ValueError("Invalid causal history timestamps")
        obs["seconds_from_anchor"]=((timestamps-row["anchor_us"])*1e-6).astype(np.float32)
        return obs

    def __getitem__(self,index):
        # Reuse the exact CNN crop, sector and labels while substituting our observation.
        return FullDataset.__getitem__(self,index)
