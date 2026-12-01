"""Fresh stationary LISA noise, physical masking, then invertible whitening."""
import json,numpy as np,torch
from single_cwt import RUN,Data,Model,inherited
from prd_physical.common import Preprocess,metric,summary
from prd_tail.settings import CAL
from prd_coherent.validation import metrics

class Noise:
    def __init__(self):
        np.float=float
        from prd_physical.physics import Simulator
        sim=Simulator();self.pre=Preprocess(np.load(CAL)['psd'],'white')
        self.n=sim.long_n;self.start=sim.pad+6000;self.psd=sim.psd.copy();self.scale=float(self.pre.sigma.mean())
        a=np.sqrt(self.n*2*self.psd/4)/self.scale;a[:,0]=0;a[:,-1]*=np.sqrt(2)
        self.amplitude=torch.tensor(a,dtype=torch.float32,device='cuda')
        self.whitener=torch.tensor(self.scale/self.pre.asd,dtype=torch.float32,device='cuda')
    def quadratures(self,count,seed):
        generator=torch.Generator(device='cuda').manual_seed(int(seed))
        return torch.randn((count,2,2,self.n//2+1),generator=generator,device='cuda')
    def from_quadratures(self,z):
        y=torch.complex(z[:,0],z[:,1])*self.amplitude
        y[...,0]=0;y[...,-1]=torch.complex(y[...,-1].real,torch.zeros_like(y[...,-1].real))
        return torch.fft.irfft(y,n=self.n)[...,self.start:self.start+1056]
    def sample(self,count,seed):return self.from_quadratures(self.quadratures(count,seed))
    def whiten(self,x):return torch.fft.irfft(torch.fft.rfft(x)*self.whitener,n=1056)

class OnlineData:
    def __init__(self,noise):
        data=Data('train');self.count=data.count;self.noise=noise
        target=np.array(data.target,copy=True)
        self.target=torch.from_numpy(target).cuda()
        self.physical=torch.tensor(noise.pre.decode(target)/noise.scale,dtype=torch.float32,device='cuda')
        self.masks=torch.stack([torch.from_numpy(np.array(b['mask'],dtype=np.uint8)).cuda() for b in data.banks])
        self.signs=torch.stack([torch.from_numpy(np.array(b['sign'],copy=True)).cuda() for b in data.banks])
    def batch(self,model,indices,seed):
        ix=torch.as_tensor(indices,device='cuda');src=ix%self.count;view=ix//self.count
        mask=self.masks[view,src].float();sign=self.signs[view,src,None,None]
        h=self.physical[src]*sign
        # Whitening and signal suppression are applied in physical order.
        x=self.noise.whiten(h*(1-mask[:,None])+self.noise.sample(len(ix),seed))
        return dict(input=x,target=self.target[src]*sign,mask=mask,sign=sign[:,0,0],bands=model.base.input_bands(x),q=torch.zeros((len(ix),2,2,16,264),device='cuda'))

class Validation:
    def __init__(self,noise):
        data=Data('validation');self.pre=noise.pre;self.count=data.count
        self.truth=self.pre.decode(np.array(data.target,copy=True));self.target=torch.from_numpy(np.array(data.target,copy=True)).cuda()
        self.mask=torch.from_numpy(np.array(data.banks[0]['mask'],dtype=np.float32)).cuda()
        stored=torch.from_numpy(np.array(data.banks[0]['input'],copy=True)).cuda()
        path=RUN/'validation_fresh.npy'
        if not path.exists():
            # CPU simulator supplies this fixed validation realization independently
            # of the GPU training-noise implementation.
            np.float=float
            from prd_physical.physics import Simulator
            sim=Simulator();raw=np.stack([sim.noise(2082200000+i)[:,6000:7056] for i in range(self.count)])
            fresh=self.pre.encode(self.truth*(1-self.mask.cpu().numpy()[:,None])+raw);np.save(path,fresh)
        fresh=torch.from_numpy(np.load(path)).cuda()
        self.inputs={'original':stored,'fresh':fresh}
    def batch(self,model,which,lo,hi):
        x=self.inputs[which][lo:hi];v=dict(input=x,target=self.target[lo:hi],mask=self.mask[lo:hi],bands=model.base.input_bands(x),q=torch.zeros((hi-lo,2,2,16,264),device='cuda'))
        if model.variant=='c0':
            from prd_frequency.features import features
            from prd_lowrank.common import legacy_features
            u=x.cpu().numpy();v['q_low']=torch.from_numpy(features(u)).cuda();v['legacy']=inherited.legacy_conv(model,legacy_features(u).cuda())
        return v

@torch.inference_mode()
def evaluate(model,val):
    model.eval();model._reg_dropout=False;sets={};preds={}
    for name in val.inputs:
        parts=[]
        for lo in range(0,val.count,64):parts.append(model(val.batch(model,name,lo,min(lo+64,val.count)))[0].cpu().numpy())
        pred=np.concatenate(parts);preds[name]=pred
        sets[name]=inherited.evaluate(pred,truth=val.truth) if name=='original' else metrics(val.truth,val.pre.decode(pred),val.pre.psd)
    return dict(score=float(np.mean([sets[k]['psd']['mean'] for k in sets])),sets=sets),preds
