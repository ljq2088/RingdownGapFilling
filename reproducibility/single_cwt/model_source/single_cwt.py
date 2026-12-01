"""Single-bank migration from the preserved learned-QKV DGF checkpoint."""
import os,sys,math,types,json,copy,hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.signal import firwin

RUN=Path(__file__).resolve().parent
PREVIOUS=RUN.parent/'ringdown_cwt_attention_20261031'
sys.path.insert(0,str(RUN/'inherited'))
import campaign as inherited
from prd_conditioned.model import context_features,phase_features,reconstruct

def configure():
    torch.set_num_threads(4);torch.set_num_interop_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(.78)

class UnifiedCWT(nn.Module):
    def __init__(self):
        super().__init__()
        centers=torch.tensor(np.r_[.00035,.0012,np.geomspace(1/528,.4,30)],dtype=torch.float32)
        freq=torch.fft.fftfreq(4096,.5)
        width=torch.maximum(centers/6,torch.tensor(1/1056))
        filters=torch.exp(-.5*((freq[None]-centers[:,None])/width[:,None])**2)
        aa=.5+.5*torch.cos(math.pi*((freq-.4)/.08).clamp(0,1))
        filters=filters*(freq>0)*aa
        filters=2*filters/filters.amax(-1,keepdim=True).clamp_min(1e-12)
        self.register_buffer('filters',filters);self.register_buffer('centers',centers)
        # Same bank supplies the inherited phase-head frequency coordinate.
        grid=np.log(centers.numpy());old=np.log(np.geomspace(.25,.002,16))
        mixing=np.zeros((16,32),np.float32)
        for i,x in enumerate(old):
            j=int(np.clip(np.searchsorted(grid,x)-1,0,30));a=float((x-grid[j])/(grid[j+1]-grid[j]))
            mixing[i,j]=1-a;mixing[i,j+1]=a
        self.register_buffer('phase_mixing',torch.from_numpy(mixing))
        self.calls=0
    def forward(self,u):
        self.calls+=1
        x=u/u.square().mean(-1,keepdim=True).sqrt().clamp_min(1e-5)
        x=F.pad(x,(528,528),mode='reflect')
        # Complex coefficients are filtered BEFORE twofold decimation.
        return torch.fft.ifft(torch.fft.fft(x,n=4096)[:,:,None]*self.filters,dim=-1)[...,528:1584:2]
    def features(self,z):
        return torch.stack((torch.asinh(z.real),torch.asinh(z.imag)),2).reshape(-1,2,32,528)
    def phase(self,z):
        zr=torch.einsum('kf,bcft->bckt',self.phase_mixing,z.real)
        zi=torch.einsum('kf,bcft->bckt',self.phase_mixing,z.imag)
        amp=(zr.square()+zi.square()).sqrt();a=torch.log1p(amp)
        x=torch.stack((a,a*zr/amp.clamp_min(1e-8),a*zi/amp.clamp_min(1e-8)),2)
        return F.adaptive_avg_pool2d(x.reshape(-1,3,16,528),(4,8)).reshape(len(z),192)

class BlurDown(nn.Module):
    def __init__(self,frequency=2,time=2):
        super().__init__();self.stride=(frequency,time)
        f=np.array([1,4,6,4,1],float)/16 if frequency==2 else np.array([1.])
        t=firwin(17,.44,window=('kaiser',8.))
        self.register_buffer('kernel',torch.tensor(f[:,None]*t[None,:],dtype=torch.float32)[None,None])
        self.padding=(8,8,len(f)//2,len(f)//2)
    def forward(self,x):
        return F.conv2d(F.pad(x,self.padding,mode='reflect'),self.kernel.expand(x.shape[1],1,-1,-1),stride=self.stride,groups=x.shape[1])

class Entrance(nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind
        self.convs=nn.ModuleList([nn.Sequential(nn.Conv2d(ci,co,3,padding=1),nn.GroupNorm(2 if co==8 else 4,co),nn.GELU()) for ci,co in [(2,8),(8,16),(16,16)]])
        self.down=nn.ModuleList([BlurDown(2,2),BlurDown(2,2),BlurDown(2 if kind=='c1' else 1,2)])
        if kind=='c1':
            self.last_down=BlurDown(2,2);self.head=nn.Conv2d(16,8,1)
            self.template=nn.Parameter(torch.zeros(1,8,2,33))
        else:
            self.head=nn.Linear(16*8,8*64)
            self.template=nn.Parameter(torch.zeros(1,8,32,64))
            self.gate=nn.Conv1d(1,8,5,padding=2);nn.init.zeros_(self.gate.weight);nn.init.zeros_(self.gate.bias)
            self.time_lowpass=BlurDown(1,1)
        nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
    def forward(self,x,mask):
        for conv,down in zip(self.convs,self.down):x=down(conv(x))
        if self.kind=='c1':return self.template+.2*self.head(self.last_down(x))
        # Keep eight frequency positions through the convolutional encoder.
        x=self.time_lowpass(x)
        x=x.permute(0,3,1,2).reshape(len(x),66,128)
        x=self.head(x).transpose(1,2)
        x=F.interpolate(x,size=32,mode='linear',align_corners=False)
        x=x.reshape(len(x),8,64,32).permute(0,1,3,2)
        gate=1+.5*torch.tanh(self.gate(F.adaptive_avg_pool1d(mask[:,None],32)))
        return self.template+.2*x*gate[...,None]

def unified_frequency_forward(self,q,low):
    x=self.unified_entry(self.current_unified,self.current_mask)
    self.current_pre=x
    if self.single_kind=='c2':self.current_tokens=x;return x
    m=self.backbone.dgf.base.encoder.QtranTimeMixer
    x=m.embedding.fc1(x.reshape(len(x),-1)).view(-1,m.channels,m.num_token,m.token_dim)
    x=m.mlp_token_dim(x).permute(0,1,3,2);x=m.mlp_num_token(x).permute(0,3,2,1)
    x=m.mlp_channel_2(x).permute(0,3,1,2);self.current_tokens=x
    return x

def packet(u,p,mask,phase,basis,noise_rms):
    f=torch.fft.rfft(p);e=torch.zeros_like(f);e[...,0]=f[...,0];e[...,-1]=f[...,-1]
    ends=torch.fft.irfft(e,n=1056);c=(p-ends).flatten(1)@basis;obs=u.flatten(1)@basis
    rms=u.square().mean((1,2)).sqrt();s=rms.clamp_min(1e-4)[:,None]*math.sqrt(2112)
    start=mask.argmax(-1).to(u.dtype)/1056;length=mask.sum(-1)/1056
    cr=u.square().mean(-1).sqrt()/rms[:,None].clamp_min(1e-4)
    extras=torch.cat((start[:,None],(start+length)[:,None],length[:,None],cr,c.norm(dim=-1,keepdim=True)/s),1)
    return dict(features=torch.cat((c/s,obs/s,extras),1),coefficients=c,scale=s,
        context=context_features(u,p,noise_rms),phase=phase,endpoint_dc=f[...,0].real/1056,
        endpoint_ny=f[...,-1].real/1056,start=start,length=length)

class Model(inherited.Model):
    def __init__(self,variant):
        super().__init__('mha')
        self.load_state_dict(torch.load(RUN/'preserved/mha_best.pth',map_location='cpu',weights_only=False)['state_dict'])
        self.variant=variant
        if variant=='c0':return
        self.cwt=UnifiedCWT()
        self.freq.frequency=nn.Identity() # Keeps the inherited feature-path dispatch.
        del self.freq.cwt_entry
        self.freq.unified_entry=Entrance(variant);self.freq.single_kind=variant
        self.freq.time_frequency_features=types.MethodType(unified_frequency_forward,self.freq)
        mixer=self.freq.backbone.dgf.base.encoder.QtranTimeMixer
        if variant=='c2':self.freq.backbone.dgf.base.encoder.QtranTimeMixer=nn.Identity()
        else:
            for name in ('mlp_time','mlp_channel','mlp_feature'):setattr(mixer,name,nn.Identity())
            for name in ('conv1','conv2','conv3'):setattr(mixer.embedding,name,nn.Identity())
        self.phase_adapter=nn.Linear(192,192)
        nn.init.eye_(self.phase_adapter.weight);nn.init.zeros_(self.phase_adapter.bias)
    def forward(self,v,**kwargs):
        if self.variant=='c0':return super().forward(v,**kwargs)
        z=self.cwt(v['input']);self.freq.current_unified=self.cwt.features(z)
        self.freq.current_mask=v['mask'].repeat_interleave(2,dim=0)
        phase=self.phase_adapter(self.cwt.phase(z));self.current_phase=phase
        dummy=v['q']
        p=self.base.backbone(v['input'],dummy,v['mask'],v['bands'],dummy)
        a=packet(v['input'],p,v['mask'],phase,self.base.backbone.adapter.basis,self.base.noise_rms)
        p=reconstruct(self.base.head,a,self.base.backbone.adapter.basis)
        a=packet(v['input'],p,v['mask'],phase,self.base.backbone.adapter.basis,self.base.noise_rms)
        return self.tail(dict(prediction=p,obs=v['input'],mask=v['mask'],scale=a['scale'],features=torch.cat((a['features'],a['context'],a['phase']),-1)))
    def parameter_groups(self,warm=False):
        self.eval();new=[];old=[]
        for name,p in self.named_parameters():
            inactive=any(s in name for s in ('QtranTimeMixer.mlp_time','QtranTimeMixer.mlp_channel.','QtranTimeMixer.mlp_feature','QtranTimeMixer.embedding.conv'))
            fresh=('unified_entry' in name or 'phase_adapter' in name)
            # The inherited soft-mask embedding is retained for checkpoint
            # compatibility; this forward path supplies masks downstream.
            dormant_mask=name.endswith('totalembedding.mask_patch')
            p.requires_grad_(not inactive and not dormant_mask and (not warm or fresh or self.variant=='c0'))
            if not inactive:(new if fresh else old).append(p)
        return [{'params':new,'name':'new'},{'params':old,'name':'inherited'}]

class Data(inherited.Data):
    def __init__(self,split,ram=False):
        super().__init__(split,ram=False)
        if ram:
            import psutil
            for bank in self.banks:
                for k in ('input','mask','sign','bands','legacy'):
                    dtype=np.float16 if k=='bands' else np.float32
                    size=bank[k].size*np.dtype(dtype).itemsize
                    if psutil.virtual_memory().available-size<7*2**30:continue
                    bank[k]=np.array(bank[k],dtype=dtype)
    def batch(self,ix,include_legacy=False):
        ix=np.asarray(ix);src=ix%self.count;view=ix//self.count;values={}
        keys=['input','mask','bands','sign']+(['q_low','legacy'] if include_legacy else [])
        for k in keys:
            a=np.empty((len(ix),)+self.banks[0][k].shape[1:],np.float32)
            for j in np.unique(view):
                pos=np.flatnonzero(view==j);a[pos]=self.banks[j][k][src[pos]]
            values[k]=torch.from_numpy(a).cuda()
        values['target']=torch.from_numpy(np.array(self.target[src],copy=True)).cuda()*values['sign'][:,None,None]
        values['q']=torch.zeros((len(ix),2,2,16,264),device='cuda')
        if include_legacy:values['legacy']=values['legacy'].reshape(-1,8,2,33)
        return values

@torch.no_grad()
def teacher_features(model,v):
    f=model.freq;f.current_cwt=model.cwt(v['input']);f.current_legacy=v['legacy']
    pre=f.current_legacy+f.frequency(v['q_low'])+f.cwt_entry(f.current_cwt)
    tokens=f.time_frequency_features(v['q'].reshape(-1,2,16,264),v['q_low'])
    return pre,tokens,phase_features(v['q_low'])

@torch.no_grad()
def validate(model,data,batch=64):
    model.eval();out=[]
    for lo in range(0,data.count,batch):
        v=data.batch(np.arange(lo,min(lo+batch,data.count)),include_legacy=model.variant=='c0')
        out.append(model(v)[0].cpu().numpy())
    p=np.concatenate(out);return inherited.evaluate(p),p

@torch.no_grad()
def calibrate(model,teacher,data,indices):
    if model.variant=='c0':return {}
    xs=[];ys=[];templates=[]
    for lo in range(0,len(indices),64):
        v=data.batch(indices[lo:lo+64],include_legacy=True)
        pre,tokens,phase=teacher_features(teacher,v)
        templates.append((pre if model.variant=='c1' else tokens).mean(0).cpu())
        xs.append(model.cwt.phase(model.cwt(v['input'])).cpu());ys.append(phase.cpu())
    model.freq.unified_entry.template.copy_(torch.stack(templates).mean(0)[None].cuda())
    x=torch.cat(xs).double();y=torch.cat(ys).double();xm=x.mean(0);ym=y.mean(0)
    xc=x-xm;yc=y-ym;gram=xc.T@xc/len(x)
    ridge=.02*gram.diagonal().mean()+1e-7
    weight=torch.linalg.solve(gram+ridge*torch.eye(192,dtype=torch.float64),xc.T@yc/len(x))
    model.phase_adapter.weight.copy_(weight.T.float().cuda());model.phase_adapter.bias.copy_((ym-xm@weight).float().cuda())
    return {'training_observations':len(x),'phase_relative_mse':float(((xc@weight+ym-y)**2).mean()/y.square().mean()),'ridge':float(ridge)}
