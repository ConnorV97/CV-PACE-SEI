#!/usr/bin/env python3
"""Isolated Connor integration: matched acquisitions, read-aware PCA, conservative damage gate.
Exploratory model only. No source edits, no hardware control. Spectrum steering only.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, platform
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.signal import fftconvolve
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits
import replay, damage_replay, raster_lowdwell, scout_refine, multipass, pca8_full, pca8, steer, evaluate, edge_signal
import beam_damage, scan_coupling
HERE=Path(__file__).resolve().parent
ARMS={'raster':raster_lowdwell,'uniform4':None,'scout':scout_refine,'multipass':multipass}
MODES=('native','guarded','guarded_weighted')
NATIVE=pca8_full.denoise

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def weighted(rates,fraction,reads,sigma,rank=8,clip_output=True):
    """Approximate inverse row-variance PCA; signed inputs, nonnegative outputs.
    Noise variance proxy uses one common observed channel-mean signal per cube.
    No true/reference spectra used. Not an exact Poisson-Gaussian likelihood.
    """
    rates=np.asarray(rates,float);f=np.asarray(fraction,float);r=np.asarray(reads,float)
    if rates.ndim!=2 or f.shape!=(len(rates),) or r.shape!=f.shape or np.any(f<=0) or np.any(r<1) or not np.isfinite(rates).all():raise ValueError('invalid acquired spectra')
    mu=max(float(np.sum(rates*f[:,None])/(f.sum()*rates.shape[1])),1e-9)
    var=(f*mu+r*sigma**2)/f**2
    w=1/var;w/=w.mean();mean=np.average(rates,axis=0,weights=w);x=(rates-mean)*np.sqrt(w[:,None])
    k=min(rank,min(x.shape)-1)
    if k<=0:
        y=np.broadcast_to(mean,rates.shape).copy();return np.maximum(y,0) if clip_output else y
    small=x.shape[0]<=x.shape[1];mat=x@x.T if small else x.T@x
    _,v=eigh(mat,subset_by_index=[mat.shape[0]-k,mat.shape[0]-1],check_finite=False)
    y=v@(v.T@x) if small else (x@v)@v.T
    y=mean+y/np.sqrt(w[:,None]);return np.maximum(y,0) if clip_output else y

class GuardedDamage(damage_replay.DamageReplay):
    """Reserve uniform completion after each proposed pass; blend toward uniform if needed.
    All prior doses immutable. Direct and worst-case spillover/transient checked before reads.
    """
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);p=self.sim.p
        y,x=np.mgrid[-self.ny+1:self.ny,-self.nx+1:self.nx]
        self.kernel=p.eta*(1+p.beta)*np.exp(-(x*x+y*y)/(2*p.sigma_px**2));self.kernel[self.ny-1,self.nx-1]=1.
        self.limit=self.requested_cap_dc*min(p.dc.values());self.adjusted=0
        if not self.feasible(np.full(self.npix,self.budget/self.npix)):raise ValueError('uniform budget is not feasible under conservative bound')
    def upper(self,f):return float(fftconvolve(f.reshape(self.ny,self.nx)*self.dose_per_fraction,self.kernel,mode='same').max())
    def feasible(self,f):return bool(np.max(f)<=self.cap+1e-12 and self.upper(f)<=self.limit-1e-9)
    def acquire(self,add):
        add=np.asarray(add,float)
        if add.shape!=(self.npix,) or not np.isfinite(add).all() or np.any(add<0):raise ValueError('invalid dose plan')
        add=np.minimum(add,self.room());total=min(float(add.sum()),self.remaining)
        if total<=1e-9:return 0.
        add=add*total/add.sum();uniform=np.full(self.npix,total/self.npix);reserve=max(0.,self.remaining-total)/self.npix
        # invariant: current dose plus uniform completion feasible
        if not self.feasible(self.fraction+add+reserve):
            if not self.feasible(self.fraction+uniform+reserve):raise RuntimeError('uniform reserve invariant broken')
            lo,hi=0.,1.
            for _ in range(35):
                mid=(lo+hi)/2
                if self.feasible(self.fraction+uniform+mid*(add-uniform)+reserve):lo=mid
                else:hi=mid
            add=uniform+lo*(add-uniform);self.adjusted+=1
        if not self.feasible(self.fraction+add+reserve):raise RuntimeError('unsafe plan')
        got=super().acquire(add)
        if abs(got-total)>1e-5 or not self.feasible(self.fraction):raise RuntimeError('dose bookkeeping failed')
        return got

def metrics(rp,clean,carbon_clean):
    ref=rp.reference; den=np.linalg.norm(ref)
    if den<=0:raise ValueError('zero reference')
    c=edge_signal.net_edge(clean,rp.energy);t=edge_signal.net_edge(ref,rp.energy)
    carbon=edge_signal.net_edge(carbon_clean,rp.energy);lo,hi=np.percentile(t,[1,99]);carbon_nrmse=100*float(np.sqrt(np.mean((carbon-t)**2))/max(hi-lo,1e-9))
    cn=np.linalg.norm(t);corr=float(np.corrcoef(c,t)[0,1]) if np.std(c)>0 and np.std(t)>0 else None
    return dict(connor_style_carbon_nrmse_pct=carbon_nrmse,cube_error_pct=100*float(np.linalg.norm(clean-ref)/den),carbon_error_pct=100*float(np.linalg.norm(c-t)/cn) if cn else None,carbon_r=corr)

def run(cube,twin,arm,variant,budget,noise,seed):
    replay.READ_NOISE_E=noise;steer.MODE='spectrum'
    if twin=='damage':rp=(damage_replay.DamageReplay if variant=='native' else GuardedDamage)(cube,.5,budget,seed=seed)
    else:
        probe=replay.Replay(cube,.5,.5,seed=seed)
        if budget>probe.cap+1e-12:raise ValueError('requested static budget exceeds cap')
        rp=replay.Replay(cube,.5,budget/probe.cap,seed=seed)
    if abs(rp.budget-budget*rp.npix)>1e-8:raise ValueError('requested budget clipped')
    pass_rows=[]
    def record(k,obj):
        pass_rows.append(dict(pass_number=k,spent=float(obj.spent),mean_reads=float(obj.reads.mean()),max_reads=int(obj.reads.max()),mean_read_variance_rate=float(np.mean(noise**2*obj.reads/np.maximum(obj.fraction,1e-30)**2))))
    def steering_pca(rates,rank=8):
        idx=np.flatnonzero(rp.fraction>0);return weighted(rates,rp.fraction[idx],rp.reads[idx],noise,rank)
    try:
        if variant in ('guarded_weighted','weighted_steering'):pca8_full.denoise=steering_pca
        if arm=='multipass':ARMS[arm].acquire(rp,after_pass=record)
        elif arm=='uniform4':
            for k,share in enumerate((.5,.25,.125,.125),1):
                rp.acquire(np.full(rp.npix,share*rp.budget/rp.npix));record(k,rp)
        else:ARMS[arm].acquire(rp);record(1,rp)
    finally:pca8_full.denoise=NATIVE
    if abs(rp.spent-rp.budget)>1e-5:raise RuntimeError('budget not consumed')
    idx,rates=rp.sampled();assert len(idx)==rp.npix
    upper=None; deposited=None;limit=None
    if twin=='damage':
        p=rp.sim.p; yy,xx=np.mgrid[-rp.ny+1:rp.ny,-rp.nx+1:rp.nx];kernel=p.eta*(1+p.beta)*np.exp(-(xx**2+yy**2)/(2*p.sigma_px**2));kernel[rp.ny-1,rp.nx-1]=1
        upper=float(fftconvolve(rp.fraction.reshape(rp.ny,rp.nx)*rp.dose_per_fraction,kernel,mode='same').max());deposited=float(rp.sim.deposited_dose_map().max());limit=.5*min(p.dc.values());assert deposited<=upper+1e-8
    key=dict(cube=cube,twin=twin,arm=arm,variant=variant,budget=budget,noise_e=noise,seed=seed)
    base={**key,'spent':rp.spent,'requested':rp.budget,'mean_reads':float(rp.reads.mean()),'max_reads':int(rp.reads.max()),'mean_read_variance_rate':float(np.mean(noise**2*rp.reads/rp.fraction**2)),'max_direct_dc':float(rp.fraction.max()*rp.dose_per_fraction/rp.dc),'upper_e_A2':upper,'deposited_e_A2':deposited,'limit_e_A2':limit,'upper_ok':None if upper is None else upper<=limit,'adjusted_passes':getattr(rp,'adjusted',0)}
    carbon_native,_=pca8.denoise(rates,rp.fraction,rp.energy)
    sel=(rp.energy>=pca8.WINDOW[0])&(rp.energy<=pca8.WINDOW[1]);carbon_weighted=rates.copy();carbon_weighted[:,sel]=weighted(rates[:,sel],rp.fraction,rp.reads,noise,clip_output=False)
    rows=[{**base,'reconstruction':name,**metrics(rp,clean,carbon)} for name,clean,carbon in [('native',NATIVE(rates),carbon_native),('read_weighted',weighted(rates,rp.fraction,rp.reads,noise),carbon_weighted)]]
    return rows,[{**key,**p} for p in pass_rows]

def write(path,rows):
    with path.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def selftest(out):
    e=np.linspace(234,745.75,128);y,x=np.indices((12,12));cube=np.broadcast_to(120*(e/234)**-2,(12,12,len(e))).copy()
    for center,field in [(290,1+x/12),(410,1+y/12),(540,1+(x+y)/24),(695,1+(x>5))]:cube+=field[...,None]*35*np.exp(-((e-center)/8)**2)
    d={'cube':cube,'energy':e,'gain':2.,'pixel_nm':3.,'dwell_s':.002,'name':'synthetic'}
    original=scan_coupling.load_cube;scan_coupling.load_cube=lambda _:d;damage_replay.scenario.cache_clear()
    damage_replay.SCENARIOS['synthetic']=('synthetic',None)
    try:
        rng=np.random.default_rng(1);a=rng.normal(10,2,(24,16));f=np.full(24,.05);reads=np.ones(24);assert np.allclose(weighted(a,f,reads,3.),NATIVE(a),atol=1e-9)
        rows=[];passes=[]
        for twin in ('static','damage'):
            for arm in ARMS:
                for variant in (('native',) if arm in ('raster','uniform4') else (('native','weighted_steering') if twin=='static' else MODES)):
                    for noise in (0.,3.):
                        r,p=run('synthetic',twin,arm,variant,.05,noise,0);rows+=r;passes+=p
        assert all(r['upper_ok'] for r in rows if r['twin']=='damage' and r['variant']!='native')
        # Deliberately concentrated request must be adjusted, not exceed dose bound.
        g=GuardedDamage('synthetic',.5,.1,seed=0);plan=np.zeros(g.npix);plan[:50]=.25;g.acquire(plan);assert g.adjusted>0 and g.feasible(g.fraction)
        out.mkdir(parents=True,exist_ok=True);write(out/'trials.csv',rows);write(out/'passes.csv',passes)
        print(json.dumps({'self_test':'PASS','acquisitions':len(rows)//2,'reconstructions':len(rows),'guard_adjustment_test':g.adjusted},indent=2))
    finally:scan_coupling.load_cube=original;damage_replay.scenario.cache_clear()

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');ap.add_argument('--data-root',type=Path);ap.add_argument('--out-dir',type=Path,required=True);ap.add_argument('--cubes',nargs='+',default=['1385','1422']);ap.add_argument('--twins',nargs='+',choices=['static','damage'],default=['damage']);ap.add_argument('--budgets',nargs='+',type=float,default=[.01,.05,.1]);ap.add_argument('--read-noise',nargs='+',type=float,default=[0.,3.,6.]);ap.add_argument('--seeds',nargs='+',type=int,default=[0,1,2,3,4]);ap.add_argument('--threads',type=int,default=4);a=ap.parse_args()
    if a.threads<1 or any(not 0<b<=.1 for b in a.budgets) or any(not math.isfinite(n) or n<0 for n in a.read_noise) or min(a.seeds)<0:ap.error('invalid parameters')
    with threadpool_limits(limits=a.threads):
        if a.self_test:selftest(a.out_dir);return
        if not a.data_root:ap.error('--data-root required')
        original=scan_coupling.load_cube;paths={}
        for sid in a.cubes:
            hits=list(a.data_root.glob('*/id'+sid+'_*.dm4'))
            if len(hits)!=1:ap.error('expected exactly one DM4 for '+sid)
            paths[sid]=hits[0]
        scan_coupling.load_cube=lambda sid:original(str(paths[str(sid)]))
        a.out_dir.mkdir(parents=True,exist_ok=False)
        files=[HERE/n for n in ('replay.py','damage_replay.py','pca8_full.py','steer.py','multipass.py','scout_refine.py','raster_lowdwell.py','edge_signal.py',Path(__file__).name)]+[HERE.parent/'beam_damage.py',HERE.parent/'scan_coupling.py',HERE.parent/'sei_physics.py',HERE.parent/'dm4_reader.py']
        protocol={'scope':'Exploratory, spectrum steering, matched reference per seed, not calibrated hardware; static cap direct only; damage guard conservative; weighted fit row variance proxy; no policy tuning','arguments':{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},'python':platform.python_version(),'hashes':{str(p.relative_to(HERE.parent.parent)):sha(p) for p in files},'datasets':{k:{'filename':p.name,'sha256':sha(p)} for k,p in paths.items()}}
        (a.out_dir/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf8')
        rows=[];passes=[]
        for cube in a.cubes:
            for twin in a.twins:
                for b in a.budgets:
                    for noise in a.read_noise:
                        for seed in a.seeds:
                            for arm in ARMS:
                                variants=('native',) if arm in ('raster','uniform4') else (('native','weighted_steering') if twin=='static' else MODES)
                                for v in variants:
                                    r,p=run(cube,twin,arm,v,b,noise,seed);rows+=r;passes+=p
                                    print(f'{len(rows)//2}: {cube} {twin} {b:g} {noise:g} {seed} {arm} {v} native={r[0]["cube_error_pct"]:.3f} weighted={r[1]["cube_error_pct"]:.3f}',flush=True)
                            write(a.out_dir/'trials.csv',rows);write(a.out_dir/'passes.csv',passes)
        groups=defaultdict(list)
        for r in rows:groups[tuple(r[k] for k in ('cube','twin','arm','variant','budget','noise_e','reconstruction'))].append(r)
        summary=[]
        for k,g in sorted(groups.items()):
            s=dict(zip(('cube','twin','arm','variant','budget','noise_e','reconstruction'),k));s['n']=len(g)
            for field in ('cube_error_pct','connor_style_carbon_nrmse_pct','carbon_error_pct','carbon_r','mean_reads','mean_read_variance_rate','upper_e_A2'):
                values=[r[field] for r in g if r[field] is not None];s['mean_'+field]=float(np.mean(values)) if values else None
            s['std_cube_error_pct']=float(np.std([r['cube_error_pct'] for r in g],ddof=1)) if len(g)>1 else None;s['upper_pass_count']=sum(r['upper_ok'] is True for r in g);summary.append(s)
        write(a.out_dir/'summary.csv',summary)
        # Pair against the corresponding raster seed and reconstruction; positive delta = worse.
        base={(r['cube'],r['twin'],r['budget'],r['noise_e'],r['seed'],r['reconstruction']):r for r in rows if r['arm']=='raster'}
        paired=[]
        for k,g in sorted(groups.items()):
            sid,twin,arm,variant,b,n,recon=k
            if arm=='raster':continue
            ds=[r['cube_error_pct']-base[(sid,twin,b,n,r['seed'],recon)]['cube_error_pct'] for r in g]
            paired.append(dict(zip(('cube','twin','arm','variant','budget','noise_e','reconstruction'),k),n=len(ds),mean_delta_pp=float(np.mean(ds)),std_delta_pp=float(np.std(ds,ddof=1)) if len(ds)>1 else None,wins=sum(d<0 for d in ds)))
        write(a.out_dir/'paired_vs_raster.csv',paired);print('COMPLETE',len(rows)//2,'acquisitions',len(rows),'reconstructions')
if __name__=='__main__':main()
