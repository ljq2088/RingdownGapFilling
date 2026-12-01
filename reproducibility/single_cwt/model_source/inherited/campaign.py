"""Isolated inherited-weight CWT and projected multihead-attention experiments.

Run preflight before launch. Training reads training and validation sources only.
Best selection uses fixed validation guards; test evaluation runs after selection.
"""
import os, sys, json, time, math, copy, types, signal, random, argparse, hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import psutil

RUN=Path(__file__).resolve().parent
sys.path.insert(0,str(RUN/'snapshot'))
from prd_conditioned.model import ConditionedDGF,packet
from prd_tail.model import TailModel
from prd_tail.objective import Objective
from prd_tail.validation import evaluate,eligible
from prd_physical.common import Preprocess,metric
from prd_tail.settings import CACHE,CAL,OUT as OLD,COHERENT
from prd_variable.settings import OUT as VAR
from prd_conditioned.settings import OUT as COND

def write(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2));tmp.replace(path)

def save(path,obj):
    path=Path(path);tmp=path.with_suffix('.tmp');torch.save(obj,tmp);tmp.replace(path)

def configure():
    torch.set_num_threads(4);torch.set_num_interop_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(.78)
    random.seed(2026103107);np.random.seed(2026103107);torch.manual_seed(2026103107)

class PhysicalCWT(nn.Module):
    """Analytic Morlet bank with anti-alias filter before fourfold subsampling.

    Nominal frequencies span the training QNM range. Frequencies below 1/T
    remain limited by the finite record and are not independent resolved modes.
    Reflection extension reduces the artificial periodic edge discontinuity.
    """
    def __init__(self):
        super().__init__();nfft=4096
        f=torch.fft.fftfreq(nfft,.5)
        centers=torch.logspace(math.log10(.00035),math.log10(.22),16)
        width=(centers/6).clamp_min(1/1056)
        w=torch.exp(-.5*((f[None]-centers[:,None])/width[:,None])**2)
        # Analytic, zero-mean, band-limited coefficients before decimation.
        aa=.5+.5*torch.cos(math.pi*((f-.20)/.05).clamp(0,1))
        w=w*(f>0)*aa
        w=w/(w.square().mean(-1,keepdim=True).sqrt().clamp_min(1e-8))
        self.register_buffer('filters',w);self.register_buffer('centers',centers)
    def forward(self,u):
        x=u/u.square().mean(-1,keepdim=True).sqrt().clamp_min(1e-5)
        x=F.pad(x,(528,528),mode='reflect')
        z=torch.fft.ifft(torch.fft.fft(x,n=4096)[:,:,None]*self.filters,dim=-1)[...,528:1584:4]
        # Cartesian coefficients avoid the wrapped-phase branch discontinuity.
        return torch.stack((torch.asinh(z.real),torch.asinh(z.imag)),2).reshape(-1,2,16,264)

class CWTEntrance(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Conv2d(2,8,3,2,1),nn.GroupNorm(2,8),nn.GELU(),nn.Conv2d(8,16,3,2,1),nn.GroupNorm(4,16),nn.GELU(),nn.Conv2d(16,16,3,2,1),nn.GroupNorm(4,16),nn.GELU())
        self.head=nn.Conv2d(16,8,1)
        nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
    def forward(self,x):return .2*self.head(self.encoder(x))

def feature_forward(self,q,low):
    m=self.backbone.dgf.base.encoder.QtranTimeMixer;e=m.embedding
    # Preserve the small residual legacy activation exactly while training
    # a fresh physical-band entrance past the saturated legacy convolutions.
    x=self.current_legacy+self.frequency(low)+self.cwt_entry(self.current_cwt)
    x=e.fc1(x.reshape(x.size(0),-1)).view(-1,m.channels,m.num_token,m.token_dim)
    x=m.mlp_token_dim(x);x=x.permute(0,1,3,2);x=m.mlp_num_token(x);x=x.permute(0,3,2,1)
    return m.mlp_channel_2(x).permute(0,3,1,2)

def projected_forward(self,src,key_padding_mask=None):
    b,c,t,d=src.shape;x=src.reshape(b*c,t,d)
    a=float(self.blend)
    old=None
    if a<1:
        score=x@x.transpose(-1,-2)/math.sqrt(d)
        if key_padding_mask is not None:score=score-5*key_padding_mask[:,None].expand(b,c,t).reshape(b*c,1,t)
        old=score.softmax(-1)@x
    if a>0:
        qkv=F.linear(x,self.self_attn.in_proj_weight,self.self_attn.in_proj_bias).reshape(b*c,t,3,self.self_attn.num_heads,d//self.self_attn.num_heads).permute(2,0,3,1,4)
        bias=None if key_padding_mask is None else -5*key_padding_mask[:,None].expand(b,c,t).reshape(b*c,1,1,t).to(x.dtype)
        z=F.scaled_dot_product_attention(qkv[0],qkv[1],qkv[2],attn_mask=bias,dropout_p=0.)
        z=self.self_attn.out_proj(z.transpose(1,2).reshape(b*c,t,d))
        out=z if a==1 else (1-a)*old+a*z
    else:out=old
    y=self.norm1(x+self.dropout(out));y=self.norm2(y+self.dropout(self.feedforward(y)))
    return y.reshape(b,c,t,d)

class Model(nn.Module):
    def __init__(self,kind='cwt'):
        super().__init__();self.kind=kind
        self.base=ConditionedDGF('noise_phase',initialize=False)
        self.base.load_state_dict(torch.load(RUN/'base_original.pth',map_location='cpu',weights_only=True)['state_dict'])
        self.tail=TailModel('tail_unet',initialize=False)
        self.tail.load_state_dict(torch.load(RUN/'tail_original.pth',map_location='cpu',weights_only=True)['state_dict'])
        self.cwt=PhysicalCWT()
        self.freq.cwt_entry=CWTEntrance()
        self.freq.time_frequency_features=types.MethodType(feature_forward,self.freq)
        for layer in self.layers:
            layer.register_buffer('blend',torch.tensor(0.))
            layer.forward=types.MethodType(projected_forward,layer)
            if kind=='mha':
                d=layer.self_attn.embed_dim
                with torch.no_grad():
                    layer.self_attn.in_proj_weight.copy_(torch.eye(d).repeat(3,1))
                    layer.self_attn.in_proj_bias.zero_();layer.self_attn.out_proj.weight.copy_(torch.eye(d));layer.self_attn.out_proj.bias.zero_()
    @property
    def freq(self):return self.base.backbone.dgf
    @property
    def layers(self):return self.freq.backbone.dgf.base.encoder.transformer.layers
    def forward(self,v,zero_cwt=False):
        self.freq.current_cwt=self.cwt(v['input'])
        self.freq.current_legacy=v['legacy']
        if zero_cwt:self.freq.current_cwt=torch.zeros_like(self.freq.current_cwt)
        p=self.base(v['input'],v.get('q'),v['mask'],v['bands'],v['q_low'])
        a=packet(v['input'],p,v['mask'],v['q_low'],self.base.backbone.adapter.basis,self.base.noise_rms)
        return self.tail(dict(prediction=p,obs=v['input'],mask=v['mask'],scale=a['scale'],features=torch.cat((a['features'],a['context'],a['phase']),-1)))
    def train_mode(self,epoch):
        # Keep inherited dropout deterministic during small-step fine tuning.
        self.eval()
        for name,p in self.named_parameters():
            inactive=('QtranTimeMixer.mlp_time' in name or 'QtranTimeMixer.mlp_channel.' in name or 'QtranTimeMixer.mlp_feature' in name or 'QtranTimeMixer.embedding.conv' in name or ('.self_attn.' in name and self.kind!='mha'))
            warm=('cwt_entry' in name) if self.kind=='cwt' else ('.self_attn.' in name or 'cwt_entry' in name)
            p.requires_grad_(not inactive and (epoch>=6 or warm))
        if self.kind=='mha':
            for layer in self.layers:layer.blend.fill_(min(1.,epoch/16))

class Data:
    def __init__(self,split,ram=False):
        self.count=60000 if split=='train' else 1500;self.banks=[]
        dirs=[VAR/'cache'/f'{split}{j}' for j in range(2 if split=='train' else 1)]
        if split=='train':dirs += [COND/'fixed_noise_cache',COHERENT/'mixed_cache']
        self.target=np.load(CACHE/(split+'_target.npy'),mmap_mode='r')
        for j,folder in enumerate(dirs):
            tail=OLD/'cache'/f'{split}{j}'
            d={k:np.load(folder/(k+'.npy'),mmap_mode='r') for k in ('bands','q_low')}
            d.update(input=np.load(tail/'obs.npy',mmap_mode='r'),mask=np.load(tail/'mask.npy',mmap_mode='r'),sign=np.load(tail/'sign.npy',mmap_mode='r'))
            # The inherited forward signature reshapes q before the replacement.
            d['q']=None
            d['legacy']=np.load(RUN/'legacy_cache'/f'{split}{j}.npy',mmap_mode='r')
            if ram:
                for k in ('bands','q_low'):
                    size=d[k].size*2
                    if psutil.virtual_memory().available-size<7*2**30:continue
                    d[k]=np.array(d[k],dtype=np.float16)
            self.banks.append(d)
    def batch(self,ix,legacy=False):
        ix=np.asarray(ix);src=ix%self.count;view=ix//self.count;values={}
        for k in ('input','mask','bands','q_low','sign','legacy'):
            a=np.empty((len(ix),)+self.banks[0][k].shape[1:],np.float32)
            for j in np.unique(view):
                pos=np.flatnonzero(view==j);a[pos]=self.banks[j][k][src[pos]]
            values[k]=torch.from_numpy(a).cuda()
        values['target']=torch.from_numpy(np.array(self.target[src],copy=True)).cuda()*values['sign'][:,None,None]
        values['q']=torch.zeros((len(ix),2,2,16,264),device='cuda')
        values['legacy']=values['legacy'].reshape(-1,8,2,33)
        if legacy:
            values['q']=torch.from_numpy(np.array(np.load(VAR/'cache/validation0/q.npy',mmap_mode='r')[src])).cuda()
        return values

@torch.no_grad()
def validation(model,data,batch=32):
    model.eval();out=[]
    for lo in range(0,data.count,batch):out.append(model(data.batch(np.arange(lo,min(lo+batch,data.count))))[0].cpu().numpy())
    p=np.concatenate(out);return evaluate(p),p

def legacy_predict(model,v):
    from prd_frequency.model import FrequencyDGF
    method=model.freq.time_frequency_features
    model.freq.time_frequency_features=types.MethodType(FrequencyDGF.time_frequency_features,model.freq)
    try:p=model(v)[0]
    finally:model.freq.time_frequency_features=method
    return p

@torch.no_grad()
def legacy_conv(model,q):
    m=model.freq.backbone.dgf.base.encoder.QtranTimeMixer
    x=m.mlp_time(q.reshape(-1,2,16,264));x=x.permute(0,2,3,1);x=m.mlp_channel(x);x=x.permute(0,3,2,1)
    x=m.mlp_feature(x).permute(0,1,3,2);e=m.embedding
    return F.relu(e.conv3(F.relu(e.conv2(F.relu(e.conv1(x))))))

def prepare_legacy(model):
    folder=RUN/'legacy_cache';folder.mkdir(exist_ok=True)
    paths=[('validation0',VAR/'cache/validation0'),('train0',VAR/'cache/train0'),('train1',VAR/'cache/train1'),('train2',COND/'fixed_noise_cache'),('train3',COHERENT/'mixed_cache')]
    for name,path in paths:
        dest=folder/(name+'.npy')
        if dest.exists():continue
        q=np.load(path/'q.npy',mmap_mode='r');a=np.lib.format.open_memmap(folder/(name+'.tmp.npy'),mode='w+',dtype='f4',shape=(len(q),2,8,2,33))
        for lo in range(0,len(q),256):a[lo:lo+256]=legacy_conv(model,torch.from_numpy(np.array(q[lo:lo+256],copy=True)).cuda()).cpu().numpy().reshape(-1,2,8,2,33)
        a.flush();del a;(folder/(name+'.tmp.npy')).replace(dest)
        print('Preserved legacy feature cache:',name,flush=True)

def preflight():
    configure();model=Model().cuda().eval();prepare_legacy(model);data=Data('validation')
    maxdiff=0.;sumdiff=0.
    with torch.no_grad():
        for lo in range(0,1500,32):
            v=data.batch(np.arange(lo,min(lo+32,1500)),legacy=True)
            p=legacy_predict(model,v);q=model(v)[0]
            maxdiff=max(maxdiff,float((p-q).abs().max()));sumdiff+=float((p-q).square().sum())
    assert maxdiff<2e-5,('initial preservation failure',maxdiff)
    baseline,p=validation(model,data);np.save(RUN/'baseline_validation_prediction.npy',p);write(RUN/'baseline_validation.json',baseline)
    report={'baseline_validation':baseline,'initial_max_difference':maxdiff,'gradient_checks':{},'test_used':False}
    train=Data('train');objective=Objective()
    for kind in ('cwt','mha'):
        del model;torch.cuda.empty_cache();model=Model(kind).cuda();model.train_mode(20)
        optimizer=torch.optim.AdamW(model.parameters(),lr=1e-5)
        v=train.batch(np.arange(128)+60000);times=[];torch.cuda.reset_peak_memory_stats()
        for step in range(8):
            torch.cuda.synchronize();start=time.monotonic();optimizer.zero_grad(set_to_none=True)
            p,aux=model(v);loss=objective(p,v,aux,20);loss.backward()
            assert torch.isfinite(loss) and all(x.grad is None or torch.isfinite(x.grad).all() for x in model.parameters())
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();torch.cuda.synchronize();times.append(time.monotonic()-start)
        grads={n:float(x.grad.norm()) for n,x in model.named_parameters() if x.grad is not None and ('cwt_entry.encoder.0.weight' in n or 'cwt_entry.head.weight' in n or '.layers.0.self_attn.in_proj_weight' in n)}
        assert all(v>0 for v in grads.values()),grads
        with torch.no_grad():
            actual=model(v)[0];ablated=model(v,zero_cwt=True)[0];influence=float((actual-ablated).square().mean().sqrt())
        assert influence>0
        # Disk round trip for model, optimizer and RNG state.
        checkpoint={'state_dict':model.state_dict(),'optimizer':optimizer.state_dict(),'rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),'kind':kind}
        save(RUN/'smoke_resume.pth',checkpoint)
        saved=torch.load(RUN/'smoke_resume.pth',map_location='cuda',weights_only=False);model.load_state_dict(saved['state_dict']);optimizer.load_state_dict(saved['optimizer'])
        with torch.no_grad():assert torch.equal(model(v)[0],actual)
        report['gradient_checks'][kind]={'mean_step_seconds':float(np.mean(times[2:])),'batch':128,'peak_gpu_gib':torch.cuda.max_memory_allocated()/2**30,'grad_norms':grads,'cwt_output_influence':influence,'loss':float(loss.detach()),'checkpoint_roundtrip_exact':True}
    report['passed']=True;write(RUN/'preflight.json',report)
    print(json.dumps(report,indent=2),flush=True)

STOP=False
def stopping(*args):
    global STOP;STOP=True

def rng_state():return {'python':random.getstate(),'numpy':np.random.get_state(),'cpu':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all()}
def restore_rng(x):random.setstate(x['python']);np.random.set_state(x['numpy']);torch.set_rng_state(x['cpu'].cpu());torch.cuda.set_rng_state_all([a.cpu() for a in x['cuda']])

def train_stage(kind,data,val,baseline,previous=None):
    path=RUN/kind;path.mkdir(exist_ok=True)
    if (path/'completed.json').exists():return json.loads((path/'completed.json').read_text())
    model=Model(kind).cuda()
    if previous:
        state=torch.load(previous,map_location='cuda',weights_only=False)['state_dict']
        model.load_state_dict(state,strict=False)
        # Identity Q/K/V initializes each learned head from the CWT representation.
        for layer in model.layers:
            d=layer.self_attn.embed_dim
            with torch.no_grad():
                layer.self_attn.in_proj_weight.copy_(torch.eye(d,device='cuda').repeat(3,1))
                layer.self_attn.in_proj_bias.zero_();layer.self_attn.out_proj.weight.copy_(torch.eye(d,device='cuda'));layer.self_attn.out_proj.bias.zero_()
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-5,weight_decay=1e-5)
    ema=copy.deepcopy(model.state_dict());best=baseline['score'];best_unconstrained=float('inf');best_epoch=0;epoch=1;offset=0;order=None
    maxepoch=180 if kind=='cwt' else 200;patience=45 if kind=='cwt' else 50;min_epoch=60
    warmup=6 if kind=='cwt' else 16
    history=[];last=path/'last.pth'
    if last.exists():
        s=torch.load(last,map_location='cuda',weights_only=False);model.load_state_dict(s['state_dict']);optimizer.load_state_dict(s['optimizer']);ema=s['ema'];epoch=s['epoch'];offset=s['offset'];order=s['order'];best=s['best'];best_epoch=s['best_epoch'];best_unconstrained=s['best_unconstrained'];history=s['history'];restore_rng(s['rng'])
    else:
        initial=copy.deepcopy(model.state_dict())
        save(path/'initial.pth',dict(state_dict=initial,kind=kind,validation=baseline,epoch=0))
        if kind=='cwt':save(path/'best.pth',dict(state_dict=initial,kind=kind,validation=baseline,epoch=0))
    total=4*data.count;batch=128;last_save=time.monotonic();start=time.monotonic()
    def snapshot(ep,off):
        save(last,dict(state_dict=model.state_dict(),optimizer=optimizer.state_dict(),ema=ema,epoch=ep,offset=off,order=order,best=best,best_epoch=best_epoch,best_unconstrained=best_unconstrained,history=history,rng=rng_state(),kind=kind))
    while epoch<=maxepoch:
        model.train_mode(epoch)
        if order is None:order=np.random.permutation(total)
        lr=(1e-4 if epoch<=warmup else 8e-6)*(.25+.75*.5*(1+math.cos(math.pi*max(0,epoch-warmup)/max(1,maxepoch-warmup))))
        for group in optimizer.param_groups:group['lr']=lr
        loss_sum=0.;steps=0;epstart=time.monotonic()
        for lo in range(offset,total,batch):
            if psutil.virtual_memory().available<2*2**30:raise RuntimeError('RAM reserve fell below 2 GiB')
            v=data.batch(order[lo:lo+batch]);optimizer.zero_grad(set_to_none=True)
            p,aux=model(v);loss=ObjectiveInstance(p,v,aux,epoch)
            if not torch.isfinite(loss):snapshot(epoch,lo);raise FloatingPointError('nonfinite objective')
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()
            with torch.no_grad():
                for k,x in model.state_dict().items():
                    if x.is_floating_point() and not k.endswith('blend'):ema[k].lerp_(x,.005)
                    else:ema[k].copy_(x)
            loss_sum+=float(loss.detach());steps+=1;offset=lo+len(v['input'])
            if os.environ.get('STARTUP_FD'):
                snapshot(epoch,offset)
                receipt=dict(pid=os.getpid(),state='first_optimizer_step_completed',stage=kind,epoch=epoch,batch=batch,loss=float(loss.detach()),time=time.time(),ram_available_gib=psutil.virtual_memory().available/2**30)
                write(RUN/'startup.json',receipt)
                os.write(int(os.environ['STARTUP_FD']),json.dumps(receipt).encode());os.close(int(os.environ.pop('STARTUP_FD')))
            if time.monotonic()-last_save>300 or STOP:
                snapshot(epoch,offset);last_save=time.monotonic()
            if STOP:
                write(RUN/'status.json',{'state':'paused','stage':kind,'epoch':epoch,'offset':offset,'resume':'python campaign.py train'});raise SystemExit(0)
        raw={k:v.detach().clone() for k,v in model.state_dict().items()};model.load_state_dict(ema)
        r,_=validation(model,val)
        valid=epoch>=warmup and eligible(r,baseline)
        if epoch>=warmup and r['score']<best_unconstrained:
            best_unconstrained=r['score'];save(path/'best_unconstrained.pth',dict(state_dict=model.state_dict(),kind=kind,validation=r,epoch=epoch))
        if valid and r['score']<best-1e-6:
            best=r['score'];best_epoch=epoch;save(path/'best.pth',dict(state_dict=model.state_dict(),kind=kind,validation=r,epoch=epoch))
        history.append(dict(epoch=epoch,loss=loss_sum/max(1,steps),lr=lr,seconds=time.monotonic()-epstart,validation=r,eligible=valid,best=best,best_epoch=best_epoch))
        write(path/'history.json',history);write(RUN/'status.json',dict(state='training',stage=kind,epoch=epoch,best=best,best_epoch=best_epoch,elapsed_seconds=time.monotonic()-start))
        print(json.dumps({'stage':kind,'epoch':epoch,'mean_mismatch':r['score'],'best':best,'eligible':valid}),flush=True)
        model.load_state_dict(raw);epoch+=1;offset=0;order=None;snapshot(epoch,0)
        if epoch>min_epoch and epoch-1-max(best_epoch,warmup)>=patience:break
    result=dict(stage=kind,epochs=epoch-1,best=best,best_epoch=best_epoch,checkpoint=str(path/'best.pth') if (path/'best.pth').exists() else None,completed=True)
    write(path/'completed.json',result);del model,optimizer,ema;torch.cuda.empty_cache();return result

def train():
    global ObjectiveInstance
    configure();signal.signal(signal.SIGTERM,stopping);signal.signal(signal.SIGINT,stopping)
    assert json.loads((RUN/'preflight.json').read_text())['passed']
    ObjectiveInstance=Objective();data=Data('train',ram=True);val=Data('validation');baseline=json.loads((RUN/'baseline_validation.json').read_text())
    first=train_stage('cwt',data,val,baseline)
    cpath=first['checkpoint'];s=torch.load(cpath,map_location='cpu',weights_only=False)
    second=train_stage('mha',data,val,s['validation'],previous=cpath)
    selected=cpath if second['checkpoint'] is None else second['checkpoint']
    write(RUN/'selection_frozen.json',dict(cwt=first,mha=second,selected=selected,selection='validation mismatch with fixed phase and tail guards; test untouched'))
    del data;torch.cuda.empty_cache()
    final_evaluation(selected,val)

def final_evaluation(selected,val):
    s=torch.load(selected,map_location='cpu',weights_only=False);model=Model(s['kind']).cuda();model.load_state_dict(s['state_dict']);model.eval()
    # Fixed validation diagnostics, including paired feature intervention.
    result,p=validation(model,val);out=[]
    with torch.no_grad():
        for lo in range(0,val.count,32):out.append(model(val.batch(np.arange(lo,min(lo+32,val.count))),zero_cwt=True)[0].cpu().numpy())
    write(RUN/'feature_diagnostic.json',{'full':result,'cwt_input_zeroed':evaluate(np.concatenate(out)),'scope':'fixed validation intervention; no retrained-ablation interpretation'})
    from prd_frequency.features import features
    from prd_lowrank.common import legacy_features
    from prd_variable.data import variable_mask
    test=OLD/'fresh_test';h=np.load(test/'truth.npy',mmap_mode='r');noise=np.load(test/'noise.npy',mmap_mode='r');seeds=np.load(test/'seeds.npy')
    mask=variable_mask(np.load(test/'mask.npy'),seeds,410000000);pre=Preprocess(np.load(CAL)['psd'],'white')
    preds=[]
    with torch.no_grad():
        for lo in range(0,len(h),32):
            hi=min(len(h),lo+32);u=pre.encode(h[lo:hi]*(1-mask[lo:hi,None])+noise[lo:hi]);x=torch.from_numpy(u).cuda()
            v={'input':x,'q':torch.zeros((len(x),2,2,16,264),device='cuda'),'q_low':torch.from_numpy(features(u)).cuda(),'bands':model.base.input_bands(x),'mask':torch.from_numpy(mask[lo:hi]).cuda()}
            v['legacy']=legacy_conv(model,legacy_features(u).cuda())
            preds.append(model(v)[0].cpu().numpy())
    p=np.concatenate(preds);np.save(RUN/'test_prediction.npy',p)
    report=evaluate(p,truth=h.astype(float));old=np.load(OLD/'variable_optimized_prediction.npy',mmap_mode='r')
    newmm=metric(h,pre.decode(p),pre.psd);oldmm=metric(h,pre.decode(old),pre.psd);delta=newmm-oldmm;rng=np.random.default_rng(2026103109)
    boots=np.array([rng.choice(delta,len(delta),replace=True).mean() for _ in range(4000)])
    report.update(paired_delta_mean=float(delta.mean()),paired_ci95=np.quantile(boots,[.025,.975]).tolist(),all_sources_retained=True,test_used_for_selection=False,checkpoint=selected,conditional_and_mode_audits='pending; old conditional results remain attributed to old weights')
    np.savez(RUN/'test_per_source.npz',new_mismatch=newmm,old_mismatch=oldmm,seeds=seeds)
    write(RUN/'final_results.json',report);write(RUN/'status.json',{'state':'completed','selected':selected,'direct_mean':report['score']})

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['preflight','train']);args=parser.parse_args()
    if args.command=='preflight':preflight()
    else:
        try:train()
        except Exception as exc:
            import traceback
            write(RUN/'failure.json',{'error':repr(exc),'traceback':traceback.format_exc(),'time':time.time()});raise
