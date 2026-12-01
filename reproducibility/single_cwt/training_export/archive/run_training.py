"""Controlled noise refresh and regularization, preserving all previous models."""
import os,sys,json,math,time,copy,gc,signal,argparse,random
from pathlib import Path
import numpy as np,torch,psutil
from torch.nn import functional as F
from single_cwt import RUN,PREVIOUS,Model,configure,inherited
from previous_training import write,save,sha,seed,rng,restore,qualified,feasible
from data_online import Noise,OnlineData,Validation,evaluate

SEED=2026110241;STOP=False
CONFIGS={'fresh':{'wd':1e-5,'sp':False,'dropout':0.},'sp':{'wd':1e-5,'sp':True,'dropout':0.},'dropout':{'wd':1e-5,'sp':False,'dropout':.05},'decay':{'wd':.01,'sp':False,'dropout':0.}}
def now():
    from datetime import datetime,timezone
    return datetime.now(timezone.utc).isoformat()
def stop(*args):
    global STOP;STOP=True

class Regularizer:
    def __init__(self,model,treatment):
        self.model=model;self.treatment=treatment;self.config=CONFIGS[treatment];self.hooks=[]
        model.parameter_groups(False);model._reg_dropout=False;model._dropout_probability=self.config['dropout']
        if self.config['dropout']:
            def hook(module,args,out):return F.dropout(out,p=model._dropout_probability,training=model._reg_dropout)
            self.hooks=[layer.feedforward.register_forward_hook(hook) for layer in model.layers]
            self.hooks.append(model.freq.unified_entry.head.register_forward_hook(hook))
        old=torch.load(RUN/'preserved/mha_best.pth',map_location='cpu',weights_only=False)['state_dict'];self.anchors=[]
        if self.config['sp']:
            for name,p in model.named_parameters():
                if p.requires_grad and name in old and p.shape==old[name].shape and not any(k in name for k in ('unified_entry','phase_adapter')):
                    anchor=old[name].to(p.device);scale=anchor.square().mean().clamp_min(1e-4)
                    self.anchors.append((p,anchor,scale))
        if self.anchors:
            self.flat_anchor=torch.cat([a.flatten() for p,a,s in self.anchors])
            self.anchor_weights=torch.cat([torch.full_like(a,1./len(self.anchors)/a.numel()).flatten()/s for p,a,s in self.anchors])
    def penalty(self):
        if not self.anchors:return torch.zeros((),device='cuda')
        # Same per-tensor normalized objective as the pilot; a single reduction
        # avoids hundreds of small GPU kernels. See fast_sp_audit.json.
        flat=torch.cat([p.reshape(-1) for p,a,s in self.anchors])
        return ((flat-self.flat_anchor).square()*self.anchor_weights).sum()
    def groups(self):
        buckets={}
        for name,p in self.model.named_parameters():
            if not p.requires_grad:continue
            kind='new' if any(k in name for k in ('unified_entry','phase_adapter')) else 'inherited'
            decay=p.ndim>1 and 'norm' not in name.lower()
            buckets.setdefault((kind,decay),[]).append(p)
        return [{'params':ps,'kind':kind,'lr':1e-5 if kind=='new' else 1e-6,'weight_decay':self.config['wd'] if decay else 0.} for (kind,decay),ps in buckets.items()]

def acceptable(r,reference):
    a,b=r['sets']['original'],reference['sets']['original']
    return r['score']<=reference['score']*1.03 and a['score']<=b['score']*1.03 and all(a[k]['mean']<=b[k]['mean']*1.02 for k in ('phase_A','phase_E','snr_ge10')) and a['tail']['intermediate']['error']['mean']<=b['tail']['intermediate']['error']['mean']*1.02
def promotion(r,reference,mha):
    return qualified(r['sets']['original'],mha['sets']['original']) and r['score']<reference['score']-1e-6

def fit(treatment,stage,data,val):
    folder=RUN/stage/treatment;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'completed.json').exists():return json.loads((folder/'completed.json').read_text())
    seed(SEED);model=Model('c2').cuda().eval()
    initial=RUN/'preserved/c2_best_25.pth' if stage=='pilot' else Path(json.loads((RUN/'selection.json').read_text())['checkpoint'])
    model.load_state_dict(torch.load(initial,map_location='cpu',weights_only=False)['state_dict'])
    regularizer=Regularizer(model,treatment);optimizer=torch.optim.AdamW(regularizer.groups())
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,factor=.5,patience=8,threshold=1e-6,threshold_mode='abs',min_lr=[1e-7 if g['kind']=='new' else 1e-8 for g in optimizer.param_groups])
    reference=json.loads((RUN/'baseline_c2.json').read_text());mha=json.loads((RUN/'baseline_mha.json').read_text())
    sp_strength=json.loads((RUN/'preflight.json').read_text())['l2sp_strength'] if regularizer.config['sp'] else 0.
    ema=copy.deepcopy(model.state_dict());names=set(dict(model.named_parameters()));epoch=1;offset=0;history=[];best=1e30;best_epoch=0;best_feasible=1e30;feasible_epoch=0;best_qualified=1e30;qualified_epoch=0;loss_sum=0.;steps=0
    last=folder/'last.pth'
    if last.exists():
        state=torch.load(last,map_location='cuda',weights_only=False);model.load_state_dict(state['state_dict']);optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler']);ema=state['ema'];restore(state['rng'])
        epoch=state['epoch'];offset=state['offset'];history=state['history'];best=state['best'];best_epoch=state['best_epoch'];best_feasible=state['best_feasible'];feasible_epoch=state['feasible_epoch'];best_qualified=state['best_qualified'];qualified_epoch=state['qualified_epoch'];loss_sum=state['loss_sum'];steps=state['steps']
    else:
        r,_=evaluate(model,val);record=dict(state_dict=model.state_dict(),variant='c2',treatment=treatment,validation=r,epoch=0)
        best=r['score'];save(folder/'initial.pth',record);save(folder/'best_any.pth',record)
        if acceptable(r,reference):best_feasible=best;save(folder/'best_feasible.pth',record)
        if promotion(r,reference,mha):best_qualified=best;save(folder/'best_qualified.pth',record)
    subset=np.random.default_rng(SEED).permutation(60000)[:6000] if stage=='pilot' else np.arange(60000)
    indices=np.concatenate([subset+60000*j for j in range(4)]);maximum=6 if stage=='pilot' else 180;batch=128;objective=inherited.Objective();last_save=time.monotonic()
    def checkpoint(ep,off):
        save(last,dict(state_dict=model.state_dict(),ema=ema,optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),rng=rng(),epoch=ep,offset=off,history=history,best=best,best_epoch=best_epoch,best_feasible=best_feasible,feasible_epoch=feasible_epoch,best_qualified=best_qualified,qualified_epoch=qualified_epoch,loss_sum=loss_sum,steps=steps,variant='c2',treatment=treatment,stage=stage,sample_seed=SEED,noise_formula='2090000000 + stage_offset + epoch*10000 + batch_index'))
    while epoch<=maximum:
        order=np.random.default_rng(SEED+epoch).permutation(indices);started=time.monotonic();first_offset=offset;new_steps=0;penalty=regularizer.penalty().detach()
        model.eval();model._reg_dropout=regularizer.config['dropout']>0
        model._dropout_probability=regularizer.config['dropout']*(min(1.,epoch/3) if stage=='pilot' else 1.)
        for lo in range(offset,len(order),batch):
            if psutil.virtual_memory().available<3*2**30:checkpoint(epoch,lo);raise RuntimeError('RAM reserve below 3 GiB')
            noise_seed=2090000000+(0 if stage=='pilot' else 100000000)+epoch*10000+lo//batch
            v=data.batch(model,order[lo:lo+batch],noise_seed);optimizer.zero_grad(set_to_none=True)
            p,aux=model(v);reconstruction=objective(p,v,aux,20);penalty=regularizer.penalty();loss=reconstruction+sp_strength*penalty
            assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()
            with torch.no_grad():
                for name,value in model.state_dict().items():
                    if name in names:ema[name].lerp_(value,.01 if stage=='pilot' else .005)
                    else:ema[name].copy_(value)
            loss_sum+=float(reconstruction.detach())*len(v['input']);steps+=len(v['input']);offset=lo+len(v['input']);new_steps+=1
            if time.monotonic()-last_save>=300 or STOP:checkpoint(epoch,offset);last_save=time.monotonic()
            if stage=='full' and os.environ.get('STARTUP_FD') and new_steps>=12:
                torch.cuda.synchronize();checkpoint(epoch,offset)
                seconds=(time.monotonic()-started)/new_steps
                receipt=dict(state='training',pid=os.getpid(),stage=stage,treatment=treatment,epoch=epoch,offset=offset,batch=batch,step_seconds=seconds,epoch_seconds_estimate=seconds*math.ceil(len(order)/batch)+20,min_epochs=60,max_epochs=180,patience=35,time=now(),checkpoint=str(last),peak_gpu_gib=torch.cuda.max_memory_allocated()/2**30,ram_available_gib=psutil.virtual_memory().available/2**30)
                write(RUN/'startup.json',receipt)
                try:os.write(int(os.environ['STARTUP_FD']),json.dumps(receipt).encode())
                except BrokenPipeError:pass
                os.close(int(os.environ.pop('STARTUP_FD')))
            if STOP:write(RUN/'status.json',dict(state='paused',stage=stage,treatment=treatment,epoch=epoch,offset=offset,time=now()));return dict(paused=True)
        raw=copy.deepcopy(model.state_dict());model.load_state_dict(ema);r,_=evaluate(model,val);ok=acceptable(r,reference);promote=promotion(r,reference,mha)
        record=dict(state_dict=model.state_dict(),variant='c2',treatment=treatment,validation=r,epoch=epoch)
        if r['score']<best-1e-6:best=r['score'];best_epoch=epoch;save(folder/'best_any.pth',record)
        if ok and r['score']<best_feasible-1e-6:best_feasible=r['score'];feasible_epoch=epoch;save(folder/'best_feasible.pth',record)
        if promote and r['score']<best_qualified-1e-6:best_qualified=r['score'];qualified_epoch=epoch;save(folder/'best_qualified.pth',record)
        if stage=='full':scheduler.step(r['score'])
        row=dict(epoch=epoch,reconstruction_loss=loss_sum/max(steps,1),validation=r,feasible=ok,qualified=promote,best=best,best_epoch=best_epoch,feasible_epoch=feasible_epoch,qualified_epoch=qualified_epoch,seconds=time.monotonic()-started,observations=steps,new_steps=new_steps,lr=[g['lr'] for g in optimizer.param_groups],sp_strength=sp_strength,dropout=model._dropout_probability)
        row['regularization_penalty_last_batch']=float(penalty.detach())
        history.append(row);write(folder/'history.json',history);write(RUN/'status.json',dict(state='training',stage=stage,treatment=treatment,time=now(),**row))
        print(json.dumps(dict(stage=stage,treatment=treatment,epoch=epoch,score=r['score'],original=r['sets']['original']['score'],fresh=r['sets']['fresh']['psd']['mean'],best=best,qualified=promote,seconds=row['seconds'])),flush=True)
        model.load_state_dict(raw);del raw;epoch+=1;offset=0;loss_sum=0.;steps=0;checkpoint(epoch,0)
        if stage=='full' and epoch>60 and epoch-1-max(feasible_epoch,qualified_epoch,1)>=35:break
    chosen=folder/('best_qualified.pth' if (folder/'best_qualified.pth').exists() else 'best_feasible.pth' if (folder/'best_feasible.pth').exists() else 'best_any.pth')
    state=torch.load(chosen,map_location='cpu',weights_only=False)
    result=dict(completed=True,treatment=treatment,stage=stage,checkpoint=str(chosen),epochs=epoch-1,best_epoch=state['epoch'],validation=state['validation'],qualified=promotion(state['validation'],reference,mha),feasible=acceptable(state['validation'],reference),time=now())
    write(folder/'completed.json',result)
    for hook in regularizer.hooks:hook.remove()
    del model,optimizer,scheduler,regularizer,ema,state;gc.collect();torch.cuda.empty_cache();return result

def pilot():
    noise=Noise();data=OnlineData(noise);val=Validation(noise);results={}
    for treatment in CONFIGS:
        result=fit(treatment,'pilot',data,val)
        if result.get('paused'):return
        results[treatment]=result;write(RUN/'pilot_results.json',results)
    write(RUN/'status.json',dict(state='pilot_completed',time=now()))

def select():
    results=json.loads((RUN/'pilot_results.json').read_text());candidates=[r for r in results.values() if r['feasible']]
    if not candidates:raise RuntimeError('No feasible pilot; revise regularization before full training')
    qualified_candidates=[r for r in candidates if r['qualified']]
    choice=min(qualified_candidates or candidates,key=lambda r:r['validation']['score'])
    choice.update(test_used=False,selection_metric='equal-weight mean of original and independent-noise validation; same sources, all retained',selected_at=now())
    write(RUN/'selection.json',choice);print(json.dumps(choice,indent=2))

def final_evaluation(choice):
    from prd_tail.settings import OUT as OLD,CAL
    from prd_physical.common import Preprocess,metric
    from prd_variable.data import variable_mask
    state=torch.load(choice['checkpoint'],map_location='cpu',weights_only=False);model=Model('c2').cuda().eval();model.load_state_dict(state['state_dict'])
    path=OLD/'fresh_test';h=np.load(path/'truth.npy',mmap_mode='r');noise=np.load(path/'noise.npy',mmap_mode='r');seeds=np.load(path/'seeds.npy');mask=variable_mask(np.load(path/'mask.npy'),seeds,410000000);pre=Preprocess(np.load(CAL)['psd'],'white');parts=[]
    with torch.inference_mode():
        for lo in range(0,len(h),64):
            hi=min(lo+64,len(h));x=torch.from_numpy(pre.encode(h[lo:hi]*(1-mask[lo:hi,None])+noise[lo:hi])).cuda();v=dict(input=x,mask=torch.from_numpy(mask[lo:hi]).cuda(),bands=model.base.input_bands(x),q=torch.zeros((len(x),2,2,16,264),device='cuda'))
            parts.append(model(v)[0].cpu().numpy())
    pred=np.concatenate(parts);np.save(RUN/'test_prediction.npy',pred);report=inherited.evaluate(pred,truth=h.astype(float));mm=metric(h,pre.decode(pred),pre.psd);reference=np.load(RUN/'preserved/mha_test_per_source.npz')['new_mismatch'];delta=mm-reference;gen=np.random.default_rng(SEED)
    boot=np.array([gen.choice(delta,len(delta),replace=True).mean() for _ in range(4000)])
    report.update(checkpoint=choice['checkpoint'],checkpoint_sha256=sha(choice['checkpoint']),validation_qualified=choice['qualified'],paired_delta_mean=float(delta.mean()),paired_ci95=np.quantile(boot,[.025,.975]).tolist(),scope='Validation-locked candidate, original 6000 test sources; previous best preserved independently of candidate outcome')
    write(RUN/'final_results.json',report);np.savez_compressed(RUN/'test_per_source.npz',new_mismatch=mm,reference_mismatch=reference,seeds=seeds)
    write(RUN/'status.json',dict(state='training_completed_evaluation_running',checkpoint=choice['checkpoint'],validation_qualified=choice['qualified'],time=now()))
    del model,state;gc.collect();torch.cuda.empty_cache()

def full():
    noise=Noise();data=OnlineData(noise);val=Validation(noise);choice=json.loads((RUN/'selection.json').read_text());result=fit(choice['treatment'],'full',data,val)
    if result.get('paused'):return
    del data,val,noise;gc.collect();torch.cuda.empty_cache()
    if not (RUN/'final_results.json').exists():final_evaluation(result)
    else:assert json.loads((RUN/'final_results.json').read_text())['checkpoint_sha256']==sha(result['checkpoint'])
    from post_training import main as post
    post();status=json.loads((RUN/'status.json').read_text());status.update(state='completed',time=now());write(RUN/'status.json',status)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['pilot','select','full']);args=parser.parse_args()
    configure();signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:globals()[args.command]()
    except Exception as exc:
        import traceback
        write(RUN/'failure.json',dict(command=args.command,error=repr(exc),traceback=traceback.format_exc(),time=now()));raise
