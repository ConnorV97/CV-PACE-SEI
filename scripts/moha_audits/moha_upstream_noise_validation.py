#!/usr/bin/env python3
"""Isolated read-noise / clipping extension to PACE-SEI upstream 3e03384.
Run inside scripts/ of the exported upstream tree. No upstream files modified.
Comparisons are exploratory, use the upstream rank-3 reference and damage model,
and do not imply calibrated detector performance or a hard dose safety gate.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, platform
import sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.interpolate import RBFInterpolator
from threadpoolctl import threadpool_limits
ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "src", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import damage_aware_scan_benchmark as up
import beam_damage as bd
FILES = {1385:'id1385_cryo_4M_LiFSI_CKedge_EELS_HL.dm4',1422:'id1422_cryo_Bisalt_SEI_CKedge_EELS_HL.dm4'}
DEFAULT_SCHEMES = ['low_dwell_raster','variable_dwell_event','poisson_dose_capped','hybrid_scout_refine','gp_ucb_dose_capped']

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def signed_reconstruction(px,py,spec,nx,ny,smoothing,rank):
    # Same spatial interpolation and rank selection as upstream, but no clip before PCA.
    if len(px)==nx*ny:
        cube=np.empty((ny,nx,spec.shape[1]),float); cube[py,px]=spec
    else:
        pts=np.column_stack([px/max(nx-1,1),py/max(ny-1,1)])
        gx,gy=np.meshgrid(np.arange(nx),np.arange(ny))
        grid=np.column_stack([gx.ravel()/max(nx-1,1),gy.ravel()/max(ny-1,1)])
        cube=RBFInterpolator(pts,spec,kernel='thin_plate_spline',smoothing=smoothing)(grid).reshape(ny,nx,-1)
    return bd.pca_denoise(cube,rank), float((cube<0).mean())

def evaluate(sc, scheme, budget, seed, noise, cap=.5, raw_reference=None):
    # Reuse the upstream acquisition and policy code unchanged. Add independent read noise
    # once per simulated read in electron-equivalent units, AFTER the upstream Poisson draw.
    # No sqrt(1-dwell) factor: unlike earlier thinning, this is a fresh Poisson acquisition.
    orig_a=up.Acquisition; orig_r=up.reconstruct_spectral_cube
    captured={}
    class NoiseAcq(orig_a):
        def __init__(self,sc,rng):
            super().__init__(sc,rng)
            native=self.sim.measure
            nrng=np.random.default_rng(np.random.SeedSequence([seed, int(budget*1e6),sum(map(ord,scheme)), 713]))
            def measure(xs,ys,dwell):
                s=native(xs,ys,dwell)
                d=np.broadcast_to(np.asarray(dwell,float),(len(s),))
                if noise: s=s+nrng.normal(0.,noise,s.shape)*sc.params.gain/(d[:,None]*sc.params.count_scale)
                return s
            self.sim.measure=measure
            captured['acq']=self
    def reconstruct(px,py,spec,nx,ny,smoothing=1e-3,pca_rank=8):
        raw,legacy=orig_r(px,py,spec,nx,ny,smoothing=smoothing,pca_rank=pca_rank)
        signed,neg=signed_reconstruction(px,py,spec,nx,ny,smoothing,pca_rank)
        captured.update(legacy=legacy,signed=signed,negative_fraction_before_pca=neg)
        return raw,legacy
    try:
        up.Acquisition=NoiseAcq; up.reconstruct_spectral_cube=reconstruct
        native_row=up.run_scheme(sc,scheme,budget,seed,cap,1e-3,pca_rank=8)['row']
    finally:
        up.Acquisition=orig_a; up.reconstruct_spectral_cube=orig_r
    a=captured['acq']; px,py,_,d,_=a.pixel_table()
    direct=float(d.max()*sc.params.full_dwell_dose)
    deposited=float(a.sim.deposited_dose_map().max()); dc=sc.params.dc['C_K']
    actual=float(a.sim.total_electron_units/(sc.nx*sc.ny))
    out=[]
    for mode in ('legacy','signed'):
        cube=captured[mode]
        m=bd.spectral_cube_metrics(sc.pristine,cube)
        edges={k:v.reshape(sc.ny,sc.nx) for k,v in bd.edge_integrals(cube.reshape(-1,cube.shape[-1]),sc.energy).items()}
        scores=up.score(sc,edges)
        row=dict(scenario=sc.key,scheme=scheme,budget=budget,seed=seed,read_noise_e=noise,mode=mode,
            actual_budget=actual,budget_error=actual-budget,within_one_full_dwell_unit=abs(actual-budget)<=1/(sc.nx*sc.ny)+1e-9,
            direct_max_e_A2=direct,deposited_max_e_A2=deposited,dc_organic=dc,
            direct_cap_ok=direct<=cap*dc+1e-9,deposited_cap_ok=deposited<=cap*dc+1e-9,
            deposited_below_dc=deposited<=dc+1e-9,visits=sum(map(len,a.d)),unique_pixels=len(px),
            negative_fraction_before_pca=captured['negative_fraction_before_pca'],
            mean_step_px=native_row['mean_step_px'],**m,**scores)
        if raw_reference is not None:
            row['cube_rel_l2_recorded_reference_pct']=bd.spectral_cube_metrics(raw_reference,cube)['cube_rel_l2_pct']
        assert math.isfinite(row['cube_rel_l2_pct'])
        if mode=='legacy': assert abs(row['cube_rel_l2_pct']-native_row['cube_err_pca8_pct'])<=0.000051
        out.append(row)
    return out

def self_test():
    # Real energy grid, artificial cube; not an experimental reproduction.
    e=np.linspace(234,745.75,2048); y,x=np.indices((12,12))
    cube=np.broadcast_to(30*(e/234)**-2,(12,12,len(e))).copy()
    for center,field in [(290,1+x/12),(410,1+y/12),(540,1+(x+y)/24),(695,1+(x>5))]:
        cube+=field[...,None]*12*np.exp(-((e-center)/6)**2)
    cube+=np.random.default_rng(1).normal(0,2,cube.shape)
    from benchmark_active_eels import CubeDataset
    original=up.load_dm4_cube
    up.load_dm4_cube=lambda p:CubeDataset('synthetic','synthetic',cube,e,'eV')
    try: sc=up.Scenario('synthetic','synthetic',Path('unused'),None,'synthetic',3,bd.DamageParams())
    finally: up.load_dm4_cube=original
    rows=[]
    for scheme in ['low_dwell_raster','variable_dwell_event','poisson_dose_capped']:
        ref=up.run_scheme(sc,scheme,.10,0,.5,1e-3)['row']
        pair=evaluate(sc,scheme,.10,0,0.,raw_reference=cube)
        assert abs(pair[0]['cube_rel_l2_pct']-ref['cube_err_pca8_pct'])<.000051
        assert abs(pair[0]['deposited_max_e_A2']-ref['max_local_dose_e_A2'])<.000051
        assert pair[0]['actual_budget']==pair[1]['actual_budget']
        rows+=pair
        pair=evaluate(sc,scheme,.10,0,3.,raw_reference=cube)
        assert pair[0]['direct_max_e_A2']==pair[1]['direct_max_e_A2']
        rows+=pair
    assert len(rows)==12
    print(json.dumps({'self_test':'PASS','synthetic_acquisitions':6,'paired_reconstructions':len(rows),'zero_noise_upstream_parity':3,'rows':rows},indent=2))

def write_csv(path, rows):
    with path.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--self-test',action='store_true')
    p.add_argument('--data-root',type=Path);p.add_argument('--out-dir',type=Path)
    p.add_argument('--budgets',nargs='+',type=float,default=[.01,.02,.05,.10]);p.add_argument('--read-noise',nargs='+',type=float,default=[0.,3.,6.])
    p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2,3,4]);p.add_argument('--schemes',nargs='+',choices=list(up.SCHEMES),default=DEFAULT_SCHEMES)
    p.add_argument('--threads',type=int,default=4);a=p.parse_args()
    if a.threads<1 or any(not math.isfinite(b) or not 0<b<=.10 for b in a.budgets) or any(not math.isfinite(n) or n<0 for n in a.read_noise) or min(a.seeds)<0: p.error('invalid parameters')
    if any(len(set(x))!=len(x) for x in (a.budgets,a.read_noise,a.seeds,a.schemes)): p.error('duplicate parameters')
    with threadpool_limits(limits=a.threads):
        if a.self_test: self_test();return
        if not a.data_root or not a.out_dir:p.error('--data-root and --out-dir required')
        a.out_dir.mkdir(parents=True,exist_ok=False)
        config={'scope':'Exploratory upstream damage-aware sensitivity; paired postprocessing, same acquisition within each pair; no policy tuning or hardware calibration.',
            'upstream_source_hashes':{str(f.relative_to(ROOT)):sha(f) for f in [ROOT/'scripts/damage_aware_scan_benchmark.py',ROOT/'scripts/compare_non_raster_scans.py',ROOT/'scripts/benchmark_active_eels.py',ROOT/'src/beam_damage.py',ROOT/'src/sei_physics.py']},
            'script_sha256':sha(__file__),'python':platform.python_version(),'budgets':a.budgets,'noise_e':a.read_noise,'seeds':a.seeds,'schemes':a.schemes,
            'damage_parameters':bd.DamageParams().__dict__,'rank_reference':3,'rank_reconstruction':8,'cap_fraction':.5,'smoothing':.001,
            'noise_model':'Fresh upstream Poisson acquisition plus independent zero-mean Gaussian noise per read in estimated electron units, constant SD; normalized by gain/(dwell*count_scale). Signed observations used for adaptive decisions in both arms. Legacy = clip after spatial interpolation before PCA; signed = retain signed interpolation until PCA output. Not identical to old binomial thinning.',
            'limitations':'Pristine reference is constructed from recorded cube with rank-3 PCA; gain and evaluation clusters reference-derived; no blind validation. Upstream policies not changed; dose caps audited post-hoc (deposited map excludes transient enhancement), not enforced. No runtime hardware control. Same original scheme RNG across noise levels; adaptive paths may differ.',
            'sources':[]}
        scenarios=[]
        for sid,name in FILES.items():
            path=a.data_root/'held_out'/name
            if not path.is_file():raise FileNotFoundError(path)
            sc=up.Scenario(str(sid),name,path,None,'exploratory',3,bd.DamageParams())
            raw=up.load_dm4_cube(path).cube
            config['sources'].append({'id':sid,'file':name,'sha256':sha(path),'info':sc.info(),'reference_l2_to_recorded_pct':bd.spectral_cube_metrics(raw,sc.pristine)['cube_rel_l2_pct']})
            scenarios.append((sc,raw))
        (a.out_dir/'protocol.json').write_text(json.dumps(config,indent=2),encoding='utf8')
        rows=[];count=0; total=len(scenarios)*len(a.budgets)*len(a.read_noise)*len(a.seeds)*len(a.schemes)
        with (a.out_dir/'trials.csv').open('w',newline='',encoding='utf8') as f:
            w=None
            for sc,raw in scenarios:
                for b in a.budgets:
                    for noise in a.read_noise:
                        for seed in a.seeds:
                            for scheme in a.schemes:
                                pair=evaluate(sc,scheme,b,seed,noise,raw_reference=raw)
                                if w is None:w=csv.DictWriter(f,fieldnames=list(pair[0]));w.writeheader()
                                w.writerows(pair);f.flush();rows.extend(pair);count+=1
                                print(f'{count}/{total}: {sc.key} budget={b:g} noise={noise:g} seed={seed} {scheme}: '+ ' / '.join(f"{r['mode']}={r['cube_rel_l2_pct']:.3f}%" for r in pair),flush=True)
        groups=defaultdict(list)
        for r in rows: groups[(r['scenario'],r['budget'],r['read_noise_e'],r['scheme'],r['mode'])].append(r)
        summary=[]
        for (sid,b,n,s,m),g in sorted(groups.items()):
            summary.append(dict(scenario=sid,budget=b,read_noise_e=n,scheme=s,mode=m,n=len(g),mean_cube_error_pct=float(np.mean([r['cube_rel_l2_pct'] for r in g])),std_cube_error_pct=float(np.std([r['cube_rel_l2_pct'] for r in g])),mean_recorded_reference_error_pct=float(np.mean([r['cube_rel_l2_recorded_reference_pct'] for r in g])),mean_chem_r=float(np.mean([r['chem_r'] for r in g])),mean_C_K_r=float(np.mean([r['C_K_r'] for r in g])),max_deposited_e_A2=max(r['deposited_max_e_A2'] for r in g),all_direct_cap_ok=all(r['direct_cap_ok'] for r in g),all_deposited_cap_ok=all(r['deposited_cap_ok'] for r in g),all_below_dc=all(r['deposited_below_dc'] for r in g),all_budget_ok=all(r['within_one_full_dwell_unit'] for r in g)))
        write_csv(a.out_dir/'summary.csv',summary)
        print(f'COMPLETE: {count} acquisitions, {len(rows)} paired reconstructions')
if __name__=='__main__':main()
