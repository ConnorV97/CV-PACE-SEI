#!/usr/bin/env python3
"""PACE-SEI: pilot-frozen noise-aware pass selection, matched prospective evaluation.
No reference access in selection, no hardware control. Policy row reuses selected fixed-arm run.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, platform, sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from threadpoolctl import threadpool_limits
import moha_multipass_validation as v

ARMS=('raster','uniform4','scout','multipass')
PASSES={'raster':1,'uniform4':4,'scout':2,'multipass':4}
# Training rows were collected before this policy was designed. No new evaluation data may enter.
PILOT_VARIANT={'raster':'native','uniform4':'native','scout':'guarded_weighted','multipass':'guarded_weighted'}
PILOT_BUDGETS=(.01,.05)
PILOT_NOISE=(0.,3.)
FROZEN_PILOT_SHA256='dbd9a440105a0a5a80fe1be142f8dfef24642a61684aaba627cd7cb388c29e82'

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def fit(path):
    if digest(path)!=FROZEN_PILOT_SHA256:raise ValueError('pilot file differs from frozen calibration evidence')
    groups=defaultdict(list); keys=set()
    with Path(path).open(newline='',encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            arm=r['arm']
            if arm not in ARMS or r['variant']!=PILOT_VARIANT[arm] or r['reconstruction']!='read_weighted':continue
            b,n=float(r['budget']),float(r['noise_e']);sid=r['cube'];seed=int(r['seed'])
            if r['twin']!='damage' or b not in PILOT_BUDGETS or n not in PILOT_NOISE or sid not in ('1385','1422') or seed not in (0,1,2):raise ValueError('unexpected pilot condition')
            key=(arm,b,n,sid,seed)
            if key in keys:raise ValueError('duplicate pilot row')
            keys.add(key);e=float(r['cube_error_pct'])
            if not math.isfinite(e) or e<0:raise ValueError('invalid pilot error')
            groups[arm,b,n].append(e*e)
    if len(keys)!=96 or any(len(groups[a,b,n])!=6 for a in ARMS for b in PILOT_BUDGETS for n in PILOT_NOISE):raise ValueError('pilot incomplete: need 96 selected rows')
    return {a:[[float(np.mean(groups[a,b,n])) for n in PILOT_NOISE] for b in PILOT_BUDGETS] for a in ARMS}

def select(model,b,n):
    """Interpolate squared percentage error in log(budget) and noise variance.
    Refuse extrapolation outside calibrated budget; for noise above 3 choose one read conservatively.
    Only configuration and frozen pilot model are inputs, never target truth or outcomes.
    """
    if not .01<=b<=.05 or not math.isfinite(n) or n<0:raise ValueError('outside policy domain')
    if n>3:return 'raster',{},'above_calibrated_noise_single_read'
    t=math.log(b/.01)/math.log(5.);u=n*n/9.
    pred={a:float((1-t)*((1-u)*m[0][0]+u*m[0][1])+t*((1-u)*m[1][0]+u*m[1][1])) for a,m in model.items()}
    arm=min(ARMS,key=lambda a:(pred[a],PASSES[a],a))
    return arm,pred,'pilot_interpolation'

def evaluate_one(model,cube,twin,b,n,seed):
    chosen,pred,reason=select(model,b,n) # frozen BEFORE any acquisition
    rows=[];passes=[]
    for arm in ARMS:
        # Equal reconstruction choice: read-weighted for all; conservative guard on every damage arm.
        variant=('guarded' if twin=='damage' else 'native') if arm in ('raster','uniform4') else ('guarded_weighted' if twin=='damage' else 'weighted_steering')
        r,p=v.run(cube,twin,arm,variant,b,n,seed)
        for x in r:
            if abs(x['spent']-x['requested'])>1e-5:raise RuntimeError('unequal budget')
            if twin=='damage' and not x['upper_ok']:raise RuntimeError('guard violation')
        rows.extend(r);passes.extend(p)
    selected=next(x for x in rows if x['arm']==chosen and x['reconstruction']=='read_weighted')
    controls={x['arm']:x for x in rows if x['reconstruction']=='read_weighted'}
    baseline=controls['raster'];oracle=min(controls,key=lambda a:controls[a]['cube_error_pct'])
    decision={k:selected[k] for k in ('cube','twin','budget','noise_e','seed')}
    decision.update(selected_arm=chosen,planned_passes=PASSES[chosen],reason=reason,
                    predicted_mse_pct2=json.dumps(pred,sort_keys=True),
                    policy_error_pct=selected['cube_error_pct'],raster_error_pct=baseline['cube_error_pct'],
                    delta_vs_raster_pp=selected['cube_error_pct']-baseline['cube_error_pct'],
                    policy_carbon_nrmse_pct=selected['connor_style_carbon_nrmse_pct'],raster_carbon_nrmse_pct=baseline['connor_style_carbon_nrmse_pct'],
                    policy_carbon_r=selected['carbon_r'],raster_carbon_r=baseline['carbon_r'],
                    policy_mean_reads=selected['mean_reads'],policy_upper_e_A2=selected['upper_e_A2'],
                    policy_upper_ok=selected['upper_ok'],oracle_arm=oracle,oracle_error_pct=controls[oracle]['cube_error_pct'],
                    regret_pp=selected['cube_error_pct']-controls[oracle]['cube_error_pct'])
    return rows,passes,decision

def summarize(ds):
    groups=defaultdict(list)
    for r in ds:groups[r['twin'],r['budget'],r['noise_e']].append(r)
    result=[]
    for (t,b,n),g in sorted(groups.items()):
        d=[r['delta_vs_raster_pp'] for r in g];s=dict(twin=t,budget=b,noise_e=n,n=len(g),selected_arm=g[0]['selected_arm'],wins_vs_raster=sum(x<0 for x in d),ties_vs_raster=sum(x==0 for x in d),losses_vs_raster=sum(x>0 for x in d))
        for k in ('policy_error_pct','raster_error_pct','delta_vs_raster_pp','policy_carbon_nrmse_pct','raster_carbon_nrmse_pct','policy_mean_reads','regret_pp'):s['mean_'+k]=float(np.mean([r[k] for r in g]))
        s['std_delta_pp']=float(np.std(d,ddof=1)) if len(d)>1 else None;result.append(s)
    return result

def selftest(model,out):
    e=np.linspace(234,745.75,128);y,x=np.indices((12,12));cube=np.broadcast_to(120*(e/234)**-2,(12,12,len(e))).copy()
    for center,field in [(290,1+x/12),(410,1+y/12),(540,1+(x+y)/24),(695,1+(x>5))]:cube+=field[...,None]*35*np.exp(-((e-center)/8)**2)
    d={'cube':cube,'energy':e,'gain':2.,'pixel_nm':3.,'dwell_s':.002,'name':'synthetic'}
    orig=v.scan_coupling.load_cube;v.scan_coupling.load_cube=lambda _:d;v.damage_replay.scenario.cache_clear();v.damage_replay.SCENARIOS['synthetic']=('synthetic',None)
    try:
        assert select(model,.01,0)[0]=='scout';assert select(model,.01,3)[0]=='raster';assert select(model,.05,6)[0]=='raster'
        try:select(model,.1,0);raise AssertionError('extrapolation accepted')
        except ValueError:pass
        rows=[];ps=[];ds=[]
        for t in ('static','damage'):
            for b,n in ((.01,0.),(.02,.5),(.05,3.)):
                r,p,s=evaluate_one(model,'synthetic',t,b,n,17);rows+=r;ps+=p;ds.append(s)
                arm=s['selected_arm'];variant=('guarded' if t=='damage' else 'native') if arm in ('raster','uniform4') else ('guarded_weighted' if t=='damage' else 'weighted_steering')
                repeat,_=v.run('synthetic',t,arm,variant,b,n,17)
                assert np.isclose(repeat[1]['cube_error_pct'],s['policy_error_pct'],rtol=1e-10,atol=1e-10)
        out.mkdir(parents=True,exist_ok=False);v.write(out/'trials.csv',rows);v.write(out/'passes.csv',ps);v.write(out/'decisions.csv',ds);v.write(out/'summary.csv',summarize(ds))
        print(json.dumps({'self_test':'PASS','fixed_acquisitions':len(rows)//2,'independent_selected_arm_repeats':len(ds),'fixed_reconstructions':len(rows),'policy_decisions':len(ds),'scope':'synthetic only'},indent=2))
    finally:v.scan_coupling.load_cube=orig;v.damage_replay.scenario.cache_clear()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--pilot',type=Path,required=True);p.add_argument('--out-dir',type=Path,required=True);p.add_argument('--self-test',action='store_true');p.add_argument('--data-root',type=Path);p.add_argument('--cubes',nargs='+',default=['1385','1422']);p.add_argument('--twin',choices=['static','damage'],default='damage');p.add_argument('--budgets',nargs='+',type=float,default=[.01,.02,.05]);p.add_argument('--noise',nargs='+',type=float,default=[0.,.5,1.,3.]);p.add_argument('--seeds',nargs='+',type=int,default=[10,11,12]);p.add_argument('--threads',type=int,default=4);a=p.parse_args()
    if a.threads<1 or any(s<3 for s in a.seeds) or any(len(set(z))!=len(z) for z in (a.cubes,a.budgets,a.noise,a.seeds)):p.error('require new seeds >=3, distinct inputs and positive thread count')
    model=fit(a.pilot)
    for b in a.budgets:
        for n in a.noise:select(model,b,n)
    with threadpool_limits(limits=a.threads):
        if a.self_test:selftest(model,a.out_dir);return
        if not a.data_root:p.error('--data-root required')
        if a.twin=='damage' and any(s not in v.damage_replay.SCENARIOS for s in a.cubes):p.error('unsupported damage cube')
        paths={}
        for s in a.cubes:
            hits=list(a.data_root.glob('*/id'+s+'_*.dm4'))
            if len(hits)!=1:p.error('expected exactly one DM4 for '+s)
            paths[s]=hits[0]
        original=v.scan_coupling.load_cube;v.scan_coupling.load_cube=lambda s:original(str(paths[str(s)]))
        # Static replay requires the absolute requested dwell to fit the direct cap. Fail early rather than silently changing budget.
        if a.twin=='static':
            for s in a.cubes:
                probe=v.replay.Replay(s,.5,.5,seed=0)
                if max(a.budgets)>probe.cap+1e-12:p.error(f'{s}: static direct cap {probe.cap:g} below requested budget; rerun using smaller allowed budgets')
        a.out_dir.mkdir(parents=True,exist_ok=False)
        source_root=Path(__file__).resolve().parent.parent.parent
        files=[Path(__file__).resolve(),Path(v.__file__).resolve()]+[source_root/'src'/'adaptive_dose'/s for s in ('replay.py','damage_replay.py','pca8_full.py','pca8.py','steer.py','multipass.py','scout_refine.py','raster_lowdwell.py','edge_signal.py','evaluate.py')]+[source_root/'src'/s for s in ('beam_damage.py','scan_coupling.py','sei_physics.py','dm4_reader.py')]
        protocol={'scope':'pilot-frozen exploratory policy; independent RNG seeds, same damage specimens previously explored; static transfer is separate; no hardware calibration; no reference used for policy decisions; policy rows reuse one fixed arm, not independent acquisitions','pilot_sha256':digest(a.pilot),'model_mse_pct2':model,'pilot_budgets':PILOT_BUDGETS,'pilot_noise':PILOT_NOISE,'arguments':{k:str(z) if isinstance(z,Path) else z for k,z in vars(a).items()},'python':platform.python_version(),'source_sha256':{str(f.relative_to(source_root)):digest(f) for f in files},'datasets':{s:{'filename':f.name,'sha256':digest(f)} for s,f in paths.items()}}
        (a.out_dir/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf8')
        rows=[];ps=[];ds=[]
        for s in a.cubes:
            for b in a.budgets:
                for n in a.noise:
                    for seed in a.seeds:
                        r,passes,d=evaluate_one(model,s,a.twin,b,n,seed);rows+=r;ps+=passes;ds.append(d)
                        print(f'{len(ds)} {s} {a.twin} b={b:g} n={n:g} seed={seed} selected={d["selected_arm"]} error={d["policy_error_pct"]:.3f} raster={d["raster_error_pct"]:.3f} regret={d["regret_pp"]:.3f}',flush=True)
                        v.write(a.out_dir/'trials.csv',rows);v.write(a.out_dir/'passes.csv',ps);v.write(a.out_dir/'decisions.csv',ds);v.write(a.out_dir/'summary.csv',summarize(ds))
        print(f'COMPLETE {len(rows)//2} fixed acquisitions {len(rows)} reconstructions {len(ds)} policy decisions',flush=True)
if __name__=='__main__':main()
