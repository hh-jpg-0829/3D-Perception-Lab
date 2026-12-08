"""Factorized spatial/temporal BEV attention with an observation-preserving CNN decoder."""
import torch
from torch import nn
from torch.nn import functional as F

from .mini_model import CameraBEV, conv_block
from .v24_attention import FactorizedPatchPreflight


GROUPS = ("T1","T2","T3")


def splat_motion_mass(velocity_mps, age_s, confidence, valid, resolution=.25):
    """Forward bilinear scatter on the ego grid (+x row, +y column); discard out-of-ROI mass."""
    b,_,h,w=velocity_mps.shape
    n,r,c=valid[:,0].nonzero(as_tuple=True)
    xy=torch.stack((r,c),dim=1).float()+velocity_mps[n,:,r,c]*age_s[n,0,r,c,None]/resolution
    lo=xy.floor().long()
    frac=xy-lo.float()
    mass=velocity_mps.new_zeros(b*h*w)
    for dr,dc in ((0,0),(0,1),(1,0),(1,1)):
        row,col=lo[:,0]+dr,lo[:,1]+dc
        inside=(row>=0)&(row<h)&(col>=0)&(col<w)
        wr=frac[:,0] if dr else 1-frac[:,0]
        wc=frac[:,1] if dc else 1-frac[:,1]
        index=n*h*w+row.clamp(0,h-1)*w+col.clamp(0,w-1)
        mass=mass.scatter_add(0,index,wr*wc*confidence[n,0,r,c]*inside)
    return mass.reshape(b,1,h,w)


class FullTransformer(nn.Module):
    def __init__(self, group, *, spatial=True, temporal=True):
        super().__init__()
        if group not in GROUPS:
            raise ValueError("Expected T1, T2 or T3")
        self.group=group
        width=16
        self.lidar=nn.Sequential(conv_block(5,width,2),conv_block(width,width,2))
        if group!="T1":
            self.camera=CameraBEV(width)
            self.radar=nn.Sequential(conv_block(5,width,2),conv_block(width,width,2))
            self.camera_gate=nn.Conv2d(2*width+1,1,1)
            self.radar_gate=nn.Conv2d(2*width+1,1,1)
        self.tokens=FactorizedPatchPreflight(modalities=1 if group=="T1" else 3,
                    spatial=2 if spatial else 0,temporal=2 if temporal else 0)
        self.token_projection=nn.Conv2d(128,width,1)
        self.decode=conv_block(2*width,width)
        self.future=nn.Conv2d(width,9,1)
        self.posterior=nn.Conv2d(width,3,1)
        if group=="T3":
            # A bias-free adapter with explicit observation support ensures an
            # absent prior contributes exactly zero, including on missing sensors.
            self.motion=nn.Conv2d(9,width,4,stride=4,bias=False)
            # Start at V5 planar velocity. Training supervision reaches this
            # residual through the occupancy heads and differentiable BEV displacement.
            self.flow_residual=nn.Conv2d(10,2,3,padding=1)
            nn.init.zeros_(self.flow_residual.weight)
            nn.init.zeros_(self.flow_residual.bias)

    def predict_planar_motion(self,inputs):
        """Per historical source cell, in m/s; a residual up to 2 m/s per axis on accepted support."""
        if self.group!="T3":
            raise ValueError("Only T3 has a measured Doppler prior")
        physical=inputs["motion_prior"].float().flatten(0,1)
        valid=inputs["motion_valid"].bool().flatten(0,1)
        lidar=inputs["lidar"].float().flatten(0,1)
        context=torch.cat((lidar,physical[:,:2]/20.,physical[:,2:]),1)
        residual=(2*self.flow_residual(context).float().tanh()).masked_fill(~valid,0.)
        measured=physical[:,:2].masked_fill(~valid,0.)
        return measured,residual,measured+residual

    def prior_features(self, inputs, shape):
        physical=inputs["motion_prior"].float().flatten(0,1)
        valid=inputs["motion_valid"].bool().flatten(0,1)
        warped=inputs["warped_history"].float().flatten(0,1)
        if physical.shape[1]!=5 or valid.shape!=physical[:,:1].shape or warped.shape!=physical[:,:3].shape:
            raise ValueError("Invalid T3 historical motion tensor")
        # Inputs stay in physical units at the dataset boundary. Divide velocity,
        # height and reflectance by fixed units for the learned adapter.
        measured,_,predicted=self.predict_planar_motion(inputs)
        src=torch.cat((predicted/20.,physical[:,2:]),dim=1).masked_fill(~valid,0.)
        dst=torch.cat((warped[:,:1],warped[:,1:2]/3.5,warped[:,2:3]/255.),dim=1)
        dst_mask=warped[:,:1]>0
        args=(physical[:,4:5],physical[:,3:4],valid)
        raw_mass=splat_motion_mass(measured,*args)
        learned_mass=splat_motion_mass(predicted,*args)
        correction=learned_mass-raw_mass
        support=F.adaptive_max_pool2d((valid|dst_mask|(learned_mass>0)|(raw_mass>0)).float(),shape)>0
        encoded=self.motion(torch.cat((src,dst.masked_fill(~dst_mask,0.),correction),dim=1))
        return encoded*support,support

    def forward(self, inputs, *, task, intervention="clean"):
        if task not in ("future","posterior"):
            raise ValueError("Unknown prediction task")
        if intervention not in ("clean","gated","camera_off","radar_off","prior_off"):
            raise ValueError("zero/shuffle must be generated from the same raw radar rows in the dataset")
        lidar=inputs["lidar"]
        if lidar.ndim!=5 or tuple(lidar.shape[1:])!=(4,5,160,160):
            raise ValueError("Expected four 160x160 LiDAR BEV observations with five channels")
        b,t,_,h,w=lidar.shape
        base=self.lidar(lidar.flatten(0,1).float())
        shape=base.shape[-2:]
        cam_gate=rad_gate=torch.zeros_like(base[:,:1])
        stems=[base]
        support=[torch.ones_like(base[:,:1],dtype=torch.bool)]
        if self.group!="T1":
            camera=torch.zeros_like(base)
            if intervention!="camera_off":
                camera,mass=self.camera(inputs["image"].flatten(0,1),inputs["intrinsics"].flatten(0,1),
                    inputs["anchor_from_camera"].flatten(0,1),inputs["camera_valid"].flatten(),shape)
                cam_gate=self.camera_gate(torch.cat((base,camera,mass),dim=1)).sigmoid()*(mass>0)
            radar=torch.zeros_like(base)
            radar_support=torch.zeros_like(rad_gate,dtype=torch.bool)
            if intervention!="radar_off":
                raw=inputs["radar"].flatten(0,1).float()
                radar=self.radar(raw)
                radar_support=F.max_pool2d(F.adaptive_max_pool2d(raw[:,:1],shape),3,stride=1,padding=1)>0
                rad_gate=self.radar_gate(torch.cat((base,radar,radar_support.float()),dim=1)).sigmoid()*radar_support
            radar=radar*rad_gate
            if self.group=="T3" and intervention not in ("radar_off","prior_off"):
                prior,prior_support=self.prior_features(inputs,shape)
                radar=radar+prior
                radar_support=radar_support|prior_support
            stems.extend((camera*cam_gate,radar))
            support.extend((cam_gate>0,radar_support))
        frames=torch.stack(stems,dim=1).reshape(b,t,len(stems),-1,*shape)
        valid=torch.cat(support,dim=1).reshape(b,t,len(stems),*shape)
        encoded=self.tokens(frames,valid,inputs["seconds_from_anchor"].float())
        # Fixed pooling keeps all four measured frames accessible when temporal
        # attention alone is ablated; every pooled token is from a causal prefix.
        context=encoded.mean(1).transpose(1,2).reshape(b,128,10,10)
        coarse=F.interpolate(self.token_projection(context),size=shape,mode="bilinear",align_corners=False)
        feat=self.decode(torch.cat((coarse,base.unflatten(0,(b,t))[:,-1]),dim=1))
        head=self.future if task=="future" else self.posterior
        occ,dyn,unc=F.interpolate(head(feat),size=(h,w),mode="bilinear",align_corners=False).chunk(3,dim=1)
        occ=occ+2*lidar[:,-1,:1].float()-.5
        def latest(gate):
            return F.interpolate(gate.unflatten(0,(b,t))[:,-1].float(),size=(h,w),mode="nearest")
        return dict(occ=occ,dynamic=dyn,uncertainty=unc,camera_gate=latest(cam_gate),radar_gate=latest(rad_gate))
