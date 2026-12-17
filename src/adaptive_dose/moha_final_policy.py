#!/usr/bin/env python3
"""Frozen configuration-aware candidate; crossed replay evaluation, no hardware control.
Damage replay uses five-arm selector; static replay retains the earlier four-arm selector.
This is a post-hoc choice of policy family; new seeds test it prospectively on previously seen specimens.
"""
import argparse, json, math, platform
from pathlib import Path
from threadpoolctl import threadpool_limits
import moha_unified_policy as u
import moha_pass_policy as old
import moha_multipass_validation as v

EXPECTED={**u.EXPECTED_DATA,'964':'8ef6f74834afec04b131dbfc3da0f685d9596b78e5a488b78d5995338e381464'}

def choose(model,twin,b,n):
    if twin=='damage': return u.select(model,b,n)[0]
    if twin=='static': return old.select({a:model[a] for a in old.ARMS},b,n)[0]
    raise ValueError('unknown replay configuration')

def record(rows,d,model,t,b,n):
    selected=choose(model,t,b,n); by={r['arm']:r for r in rows}; r=by[selected]
    return {**d,'configuration_arm':selected,'configuration_error_pct':r['cube_error_pct'],'configuration_carbon_nrmse_pct':r['connor_style_carbon_nrmse_pct'],'configuration_carbon_r':r['carbon_r'],'configuration_coverage':r['coverage'],'configuration_delta_vs_raster_pp':r['cube_error_pct']-by['raster']['cube_error_pct']}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--pilot',type=Path,required=True);p.add_argument('--model',type=Path,required=True);p.add_argument('--data-root',type=Path);p.add_argument('--out-dir',type=Path,required=True);p.add_argument('--budgets',type=float,nargs='+',default=[.01]);p.add_argument('--noise',type=float,nargs='+',default=[0.,3.]);p.add_argument('--seeds',type=int,nargs='+',default=[30,31,32]);p.add_argument('--threads',type=int,default=4);p.add_argument('--self-test',action='store_true');a=p.parse_args()
    artifact=json.loads(a.model.read_text(encoding='utf8'));model=artifact['model_mse_pct2'];base=old.fit(a.pilot)
    if artifact['source_sha256']!=u.hashes() or artifact['pilot_sha256']!=old.digest(a.pilot) or artifact['datasets']!=u.EXPECTED_DATA or artifact['scope']!='recorded calibration anchors only' or artifact['seeds']!=list(u.CAL_SEEDS) or artifact['calibration_sha256']!=old.digest(a.model.parent/'calibration.csv') or any(model[k]!=base[k] for k in base):p.error('frozen calibration provenance mismatch')
    u.validate_calibration(a.model.parent/'calibration.csv',model)
    if a.threads<1 or min(a.seeds)<30 or any(len(set(x))!=len(x) for x in [a.budgets,a.noise,a.seeds]):p.error('positive threads, unique parameters, seeds >=30 required')
    for b in a.budgets:
        for n in a.noise:
            for t in ['damage','static']:choose(model,t,b,n)
    if a.self_test:
        assert choose(model,'damage',.01,3.)=='poisson';assert choose(model,'static',.01,3.)=='raster';assert choose(model,'damage',.01,0.)=='scout';assert choose(model,'static',.01,0.)=='scout'
        try:choose(model,'static',.1,3.);raise AssertionError('out-of-domain accepted')
        except ValueError:pass
        a.out_dir.mkdir(parents=True,exist_ok=False);(a.out_dir/'selftest.json').write_text(json.dumps({'selector_selftest':'PASS','scope':'frozen provenance and selector branches only'},indent=2));print('SELECTOR SELF-TEST PASS');return
    if not a.data_root:p.error('data root required')
    cubes=('964','1385');paths={}
    for c in cubes:
        hits=list(a.data_root.glob('*/id'+c+'_*.dm4'))
        if len(hits)!=1 or old.digest(hits[0])!=EXPECTED[c]:p.error('missing or mismatched dataset '+c)
        paths[c]=hits[0]
    a.out_dir.mkdir(parents=True,exist_ok=False)
    prot=dict(scope='crossed replay evaluation, two previously explored specimens, frozen configuration rule, new RNG seeds, no hardware calibration; decision rows reuse fixed arms',model_sha256=old.digest(a.model),pilot_sha256=old.digest(a.pilot),source_sha256={**u.hashes(),'src/adaptive_dose/moha_final_policy.py':old.digest(Path(__file__))},datasets={c:old.digest(f) for c,f in paths.items()},arguments={k:str(x) if isinstance(x,Path) else x for k,x in vars(a).items()},python=platform.python_version(),cubes=cubes,twins=['damage','static'])
    (a.out_dir/'protocol.json').write_text(json.dumps(prot,indent=2),encoding='utf8')
    orig=v.scan_coupling.load_cube;v.scan_coupling.load_cube=lambda c:orig(str(paths[str(c)]));v.damage_replay.scenario.cache_clear();rows=[];ds=[]
    try:
        with threadpool_limits(limits=a.threads):
            for c in cubes:
                for t in ['damage','static']:
                    for b in a.budgets:
                        for n in a.noise:
                            for s in a.seeds:
                                r,d=u.evaluate(model,c,t,b,n,s);rows+=r;ds.append(record(r,d,model,t,b,n));print(f'{len(ds)} {c} {t} {b} {n} {s} {ds[-1]["configuration_arm"]}: {ds[-1]["configuration_error_pct"]:.3f}% vs raster {d["raster_error_pct"]:.3f}%',flush=True);v.write(a.out_dir/'trials.csv',rows);v.write(a.out_dir/'decisions.csv',ds)
        print('COMPLETE',len(rows),'acquisitions',len(ds),'matched policy decisions')
    finally:v.scan_coupling.load_cube=orig;v.damage_replay.scenario.cache_clear()
if __name__=='__main__':main()
