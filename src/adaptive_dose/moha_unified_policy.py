#!/usr/bin/env python3
"""Unified PACE-SEI policy: add conservative blue-noise sparse acquisition to frozen pass selector.
No hardware control. Calibration and prospective evaluation separated. Only configuration enters selector.
"""
from __future__ import annotations
import argparse, csv, json, math, platform
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.interpolate import RBFInterpolator
from threadpoolctl import threadpool_limits
import moha_multipass_validation as v
import moha_pass_policy as old

ARMS=old.ARMS+('poisson',)
ANCHORS=(.01,.05)
NOISE=(0.,3.)
CAL_SEEDS=(0,1,2)
CAL_CUBES=('1385','1422')
EXPECTED_DATA={'1385':'99b17dfc0eea00746924f417d0ea5d83cea3d8fd7e0cfe7a4ebb7633f49b247e','1422':'c62f0616911709e27404789008c15d7aa0222af7252b7d1b1cc4cf1f7dc9abc0'}
ROOT=Path(__file__).resolve().parents[2]

def hashes():
    names=['moha_unified_policy.py','moha_pass_policy.py','moha_multipass_validation.py','replay.py','damage_replay.py','pca8_full.py','pca8.py','steer.py','multipass.py','scout_refine.py','raster_lowdwell.py','edge_signal.py','evaluate.py']
    files=[Path(__file__).parent/n for n in names]+[ROOT/'src'/n for n in ['beam_damage.py','scan_coupling.py','sei_physics.py','dm4_reader.py']]
    return {p.relative_to(ROOT).as_posix():old.digest(p) for p in files}

def blue_order(nx,ny,seed):
    """Mitchell-style 40 candidate ordering; all corners first. Geometry only."""
    y,x=np.indices((ny,nx));xy=np.column_stack((x.ravel(),y.ravel())).astype(float)
    chosen=list(dict.fromkeys([0,nx-1,(ny-1)*nx,ny*nx-1]));pool=[i for i in range(nx*ny) if i not in chosen]
    rng=np.random.default_rng(seed+101);dist=np.min(np.sum((xy[:,None]-xy[chosen][None,:])**2,axis=2),axis=1)
    while pool:
        cand=rng.choice(len(pool),size=min(40,len(pool)),replace=False);j=int(cand[np.argmax(dist[np.asarray(pool)[cand]])]);idx=pool.pop(j);chosen.append(idx)
        dist=np.minimum(dist,np.sum((xy-xy[idx])**2,axis=1))
    return np.asarray(chosen,int)

def plan(rp,seed,twin):
    n=rp.npix;order=blue_order(rp.nx,rp.ny,seed)
    m=min(n,max(6,math.ceil(rp.budget/rp.cap)))
    while True:
        add=np.zeros(n);add[order[:m]]=rp.budget/m
        feasible=bool(add.max()<=rp.cap+1e-12)
        if twin=='damage':feasible=feasible and rp.feasible(add)
        if feasible:return add
        if m==n:raise RuntimeError('equal-budget sparse plan infeasible')
        m=min(n,max(m+1,math.ceil(m*1.1)))

def interpolate(rp,idx,rates):
    y,x=np.indices((rp.ny,rp.nx));xy=np.column_stack((x.ravel()/max(1,rp.nx-1),y.ravel()/max(1,rp.ny-1)))
    if len(idx)==rp.npix:return rates.copy()
    if len(idx)<3 or np.linalg.matrix_rank(np.column_stack([np.ones(len(idx)),xy[idx]]))<3:
        # degenerate geometries are not part of recorded tests; fail closed.
        raise ValueError('TPS needs noncollinear points')
    out=RBFInterpolator(xy[idx],rates,kernel='thin_plate_spline',smoothing=1e-6)(xy)
    if not np.isfinite(out).all():raise RuntimeError('nonfinite interpolation')
    return out

def sparse(cube,twin,b,n,seed):
    v.replay.READ_NOISE_E=n
    if twin=='damage':rp=v.GuardedDamage(cube,.5,b,seed=seed)
    else:
        probe=v.replay.Replay(cube,.5,.5,seed=seed)
        if b>probe.cap+1e-12:raise ValueError('static cap below requested budget')
        rp=v.replay.Replay(cube,.5,b/probe.cap,seed=seed)
    add=plan(rp,seed,twin);rp.acquire(add)
    if abs(rp.spent-rp.budget)>1e-5 or not np.allclose(rp.fraction,add,rtol=0,atol=1e-9):raise RuntimeError('sparse plan altered or budget mismatch')
    idx,rates=rp.sampled();assert np.all(rp.reads[idx]==1)
    full=interpolate(rp,idx,rates) # signed until final full spectrum PCA
    clean=v.weighted(full,np.ones(rp.npix),np.ones(rp.npix),0.)
    sel=(rp.energy>=v.pca8.WINDOW[0])&(rp.energy<=v.pca8.WINDOW[1]);carbon=full.copy();carbon[:,sel]=v.weighted(full[:,sel],np.ones(rp.npix),np.ones(rp.npix),0.,clip_output=False)
    upper=deposited=limit=ok=None
    if twin=='damage':
        upper=rp.upper(rp.fraction);deposited=float(rp.sim.deposited_dose_map().max());limit=rp.limit;ok=rp.feasible(rp.fraction)
        if not ok or deposited>upper+1e-8:raise RuntimeError('dose bound failed')
    return dict(cube=cube,twin=twin,arm='poisson',variant='guarded_sparse' if twin=='damage' else 'direct_capped_sparse',budget=b,noise_e=n,seed=seed,spent=rp.spent,requested=rp.budget,mean_reads=float(rp.reads.mean()),max_reads=int(rp.reads.max()),mean_read_variance_rate=float(np.mean(n*n/rp.fraction[idx]**2)),max_direct_dc=float(rp.fraction.max()*rp.dose_per_fraction/rp.dc),upper_e_A2=upper,deposited_e_A2=deposited,limit_e_A2=limit,upper_ok=ok,adjusted_passes=getattr(rp,'adjusted',0),reconstruction='read_weighted',**v.metrics(rp,clean,carbon),coverage=float(len(idx)/rp.npix),max_dwell=float(rp.fraction.max()))

def dense(cube,twin,arm,b,n,seed):
    variant=('guarded' if twin=='damage' else 'native') if arm in ('raster','uniform4') else ('guarded_weighted' if twin=='damage' else 'weighted_steering')
    rows,_=v.run(cube,twin,arm,variant,b,n,seed)
    r=next(x for x in rows if x['reconstruction']=='read_weighted');r.update(coverage=1.,max_dwell=None)
    if abs(r['spent']-r['requested'])>1e-5 or (twin=='damage' and not r['upper_ok']):raise RuntimeError('dense budget/guard mismatch')
    return r

def select(model,b,n):
    if not .01<=b<=.05 or not 0<=n<=3:raise ValueError('outside frozen calibration domain')
    t=math.log(b/.01)/math.log(5.);u=n*n/9.
    scores={a:float((1-t)*((1-u)*m[0][0]+u*m[0][1])+t*((1-u)*m[1][0]+u*m[1][1])) for a,m in model.items()}
    return min(ARMS,key=lambda a:(scores[a],1 if a=='poisson' else old.PASSES[a],a)),scores

def calibrate(base,cubes,seeds):
    rows=[sparse(c,'damage',b,n,s) for b in ANCHORS for n in NOISE for c in cubes for s in seeds]
    model={**base,'poisson':[[float(np.mean([r['cube_error_pct']**2 for r in rows if r['budget']==b and r['noise_e']==n])) for n in NOISE] for b in ANCHORS]}
    return model,rows

def validate_calibration(path,model):
    groups=defaultdict(list);seen=set()
    with path.open(newline='',encoding='utf8') as f:
        for r in csv.DictReader(f):
            c,b,n,s=r['cube'],float(r['budget']),float(r['noise_e']),int(r['seed'])
            key=(c,b,n,s);err=float(r['cube_error_pct'])
            if c not in CAL_CUBES or b not in ANCHORS or n not in NOISE or s not in CAL_SEEDS or key in seen or r['twin']!='damage' or r['arm']!='poisson' or r['upper_ok']!='True' or not math.isfinite(err) or err<0 or abs(float(r['spent'])-float(r['requested']))>1e-5:raise ValueError('invalid sparse calibration row')
            seen.add(key);groups[b,n].append(err**2)
    if len(seen)!=24:raise ValueError('incomplete calibration')
    fitted=[[float(np.mean(groups[b,n])) for n in NOISE] for b in ANCHORS]
    if set(model)!=set(ARMS) or not np.allclose(model['poisson'],fitted,rtol=1e-12,atol=1e-12):raise ValueError('model does not match calibration rows')

def evaluate(model,c,t,b,n,s):
    chosen,pred=select(model,b,n);previous,_,_=old.select({a:model[a] for a in old.ARMS},b,n)
    rows=[dense(c,t,a,b,n,s) for a in old.ARMS]+[sparse(c,t,b,n,s)]
    by={r['arm']:r for r in rows};a=by[chosen];base=by['raster'];prior=by[previous];oracle=min(rows,key=lambda r:r['cube_error_pct'])
    d=dict(cube=c,twin=t,budget=b,noise_e=n,seed=s,selected_arm=chosen,previous_arm=previous,predicted_mse_pct2=json.dumps(pred,sort_keys=True),policy_error_pct=a['cube_error_pct'],old_policy_error_pct=prior['cube_error_pct'],raster_error_pct=base['cube_error_pct'],poisson_error_pct=by['poisson']['cube_error_pct'],delta_vs_raster_pp=a['cube_error_pct']-base['cube_error_pct'],delta_vs_old_pp=a['cube_error_pct']-prior['cube_error_pct'],policy_carbon_nrmse_pct=a['connor_style_carbon_nrmse_pct'],raster_carbon_nrmse_pct=base['connor_style_carbon_nrmse_pct'],policy_carbon_r=a['carbon_r'],raster_carbon_r=base['carbon_r'],policy_mean_reads=a['mean_reads'],policy_coverage=a['coverage'],policy_upper_ok=a['upper_ok'],oracle_arm=oracle['arm'],regret_pp=a['cube_error_pct']-oracle['cube_error_pct'])
    return rows,d

def summary(ds):
    groups=defaultdict(list)
    for r in ds:groups[r['twin'],r['budget'],r['noise_e']].append(r)
    out=[]
    for (t,b,n),g in sorted(groups.items()):
        row=dict(twin=t,budget=b,noise_e=n,n=len(g),selected_arm=g[0]['selected_arm'],previous_arm=g[0]['previous_arm'])
        for k in ('policy_error_pct','old_policy_error_pct','raster_error_pct','poisson_error_pct','delta_vs_raster_pp','delta_vs_old_pp','policy_carbon_nrmse_pct','raster_carbon_nrmse_pct','policy_mean_reads','policy_coverage','regret_pp'):row['mean_'+k]=float(np.mean([r[k] for r in g]))
        row.update(wins_vs_raster=sum(r['delta_vs_raster_pp']<0 for r in g),ties_vs_raster=sum(r['delta_vs_raster_pp']==0 for r in g),wins_vs_old=sum(r['delta_vs_old_pp']<0 for r in g));out.append(row)
    return out

def selftest(base,out):
    e=np.linspace(234,745.75,128);y,x=np.indices((12,12));cube=np.broadcast_to(120*(e/234)**-2,(12,12,len(e))).copy()
    for center,field in [(290,1+x/12),(410,1+y/12),(540,1+(x+y)/24),(695,1+(x>5))]:cube+=field[...,None]*35*np.exp(-((e-center)/8)**2)
    d={'cube':cube,'energy':e,'gain':2.,'pixel_nm':3.,'dwell_s':.002,'name':'synthetic'}
    orig=v.scan_coupling.load_cube;v.scan_coupling.load_cube=lambda _:d;v.damage_replay.scenario.cache_clear();v.damage_replay.SCENARIOS['synthetic']=('synthetic',None)
    try:
        model,cal=calibrate(base,('synthetic',),(0,));rows=[];ds=[]
        for t in ('damage','static'):
            for b,n in ((.01,0.),(.02,.5),(.05,3.)):
                r,s=evaluate(model,'synthetic',t,b,n,20);rows+=r;ds.append(s)
                p=next(x for x in r if x['arm']=='poisson');repeat=sparse('synthetic',t,b,n,20);assert np.isclose(p['cube_error_pct'],repeat['cube_error_pct'],rtol=1e-10);assert p['max_reads']==1
        assert all(r['upper_ok'] for r in rows+cal if r['twin']=='damage')
        assert len(np.unique(blue_order(12,12,20)))==144
        # Exercise the sparse selection branch even if mixed synthetic/recorded scores do not select it.
        forced={**model,'poisson':[[0.,0.],[0.,0.]]};assert select(forced,.01,3.)[0]=='poisson'
        try:select(model,.1,0.);raise AssertionError('extrapolation accepted')
        except ValueError:pass
        v.write(out/'calibration.csv',cal);v.write(out/'trials.csv',rows);v.write(out/'decisions.csv',ds);v.write(out/'summary.csv',summary(ds))
        print(json.dumps(dict(self_test='PASS',calibration_acquisitions=len(cal),evaluation_acquisitions=len(rows),sparse_repeat_acquisitions=len(ds),policy_decisions=len(ds),scope='synthetic only'),indent=2))
    finally:v.scan_coupling.load_cube=orig;v.damage_replay.scenario.cache_clear()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',choices=['self-test','calibrate','evaluate'],required=True);p.add_argument('--pilot',type=Path,required=True);p.add_argument('--out-dir',type=Path,required=True);p.add_argument('--model',type=Path);p.add_argument('--data-root',type=Path);p.add_argument('--cubes',nargs='+',default=list(CAL_CUBES));p.add_argument('--twin',choices=['static','damage'],default='damage');p.add_argument('--budgets',nargs='+',type=float,default=[.01,.02,.05]);p.add_argument('--noise',nargs='+',type=float,default=[0.,.5,1.,3.]);p.add_argument('--seeds',nargs='+',type=int,default=[20,21,22]);p.add_argument('--threads',type=int,default=4);a=p.parse_args()
    base=old.fit(a.pilot);source=hashes()
    if a.threads<1:p.error('positive threads required')
    if a.stage=='calibrate' and a.twin!='damage':p.error('calibration must use damage twin')
    if a.stage=='evaluate':
        if not a.model or min(a.seeds)<20 or any(len(set(z))!=len(z) for z in (a.cubes,a.budgets,a.noise,a.seeds)):p.error('model and unique new seeds >=20 required')
        artifact=json.loads(a.model.read_text(encoding='utf8'));model=artifact['model_mse_pct2']
        if artifact['source_sha256']!=source or artifact['pilot_sha256']!=old.digest(a.pilot) or artifact['datasets']!=EXPECTED_DATA or artifact['scope']!='recorded calibration anchors only' or artifact['seeds']!=list(CAL_SEEDS) or old.digest(a.model.parent/'calibration.csv')!=artifact['calibration_sha256'] or any(model[k]!=base[k] for k in base):p.error('frozen model provenance mismatch')
        validate_calibration(a.model.parent/'calibration.csv',model)
        for b in a.budgets:
            for n in a.noise:select(model,b,n)
    a.out_dir.mkdir(parents=True,exist_ok=False)
    with threadpool_limits(limits=a.threads):
        if a.stage=='self-test':selftest(base,a.out_dir);return
        if not a.data_root:p.error('data root required')
        cubes=CAL_CUBES if a.stage=='calibrate' else a.cubes
        if a.twin=='damage' and any(c not in v.damage_replay.SCENARIOS for c in cubes):p.error('unsupported damage cube')
        paths={}
        for c in cubes:
            physical=c.split('-')[0];hits=list(a.data_root.glob('*/id'+physical+'_*.dm4'))
            if len(hits)!=1:p.error('expected exactly one dataset for '+c)
            paths[physical]=hits[0]
        datasets={c:old.digest(f) for c,f in paths.items()}
        if any(datasets[c]!=EXPECTED_DATA[c] for c in datasets if c in EXPECTED_DATA):p.error('dataset differs from pilot')
        original=v.scan_coupling.load_cube;v.scan_coupling.load_cube=lambda c:original(str(paths[str(c)]));v.damage_replay.scenario.cache_clear()
        protocol=dict(scope='simulation only; policy decisions reuse fixed arms; no hardware calibration; static direct cap only',arguments={k:str(z) if isinstance(z,Path) else z for k,z in vars(a).items()},source_sha256=source,datasets=datasets,pilot_sha256=old.digest(a.pilot),python=platform.python_version(),numpy=np.__version__)
        if a.stage=='calibrate':
            model,rows=calibrate(base,CAL_CUBES,CAL_SEEDS);v.write(a.out_dir/'calibration.csv',rows);validate_calibration(a.out_dir/'calibration.csv',model)
            frozen=dict(scope='recorded calibration anchors only',model_mse_pct2=model,pilot_sha256=old.digest(a.pilot),source_sha256=source,datasets=datasets,seeds=list(CAL_SEEDS),calibration_sha256=old.digest(a.out_dir/'calibration.csv'))
            (a.out_dir/'model.json').write_text(json.dumps(frozen,indent=2),encoding='utf8');print('CALIBRATION COMPLETE',len(rows),json.dumps(model))
        else:
            protocol.update(model_sha256=old.digest(a.model),model_mse_pct2=model);(a.out_dir/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf8');rows=[];ds=[]
            for c in cubes:
                for b in a.budgets:
                    for n in a.noise:
                        for s in a.seeds:
                            r,d=evaluate(model,c,a.twin,b,n,s);rows+=r;ds.append(d);print(f'{len(ds)} {c} {b:g} {n:g} {s}: {d["selected_arm"]} {d["policy_error_pct"]:.3f} vs raster {d["raster_error_pct"]:.3f} old {d["old_policy_error_pct"]:.3f}',flush=True)
                            v.write(a.out_dir/'trials.csv',rows);v.write(a.out_dir/'decisions.csv',ds);v.write(a.out_dir/'summary.csv',summary(ds))
            print('COMPLETE',len(rows),'fixed acquisitions',len(ds),'policy decisions')
        (a.out_dir/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf8')
if __name__=='__main__':main()
