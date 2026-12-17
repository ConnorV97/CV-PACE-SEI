#!/usr/bin/env python3
"""PACE-SEI: conservative cumulative-dose gate and equal-budget Poisson planner.
Model-only, not an instrument safety controller. Run alongside moha_upstream_noise_validation.py.
No changes to upstream source. Sequential single-process evaluation only.
"""
from __future__ import annotations
import argparse, json, math, platform
from pathlib import Path
from collections import defaultdict
from functools import lru_cache
import numpy as np
from scipy.signal import fftconvolve
from threadpoolctl import threadpool_limits
import moha_upstream_noise_validation as nv
up, bd = nv.up, nv.bd

class DoseRejected(ValueError): pass

class Gate:
    """Positive linear upper bound for all grid points, all future visit times.
    Same-pixel weight=1; other weights=eta*(1+beta)*Gaussian. Ignores recovery
    deliberately; bounds the upstream effective pre-dose plus own visit dose.
    Does not bound physics outside the assumed model or outside the grid.
    """
    def __init__(self, nx, ny, p, cap=.5, budget_units=math.inf):
        self.nx,self.ny,self.p=nx,ny,p
        vals=[p.full_dwell_dose,p.eta,p.beta,p.sigma_px,p.tau,cap,*p.dc.values()]
        if not all(math.isfinite(v) for v in vals) or min(p.full_dwell_dose,p.sigma_px,p.tau,cap,*p.dc.values())<=0 or min(p.eta,p.beta)<0 or cap>1 or budget_units<=0 or math.isnan(budget_units):
            raise ValueError('invalid gate parameters')
        self.limit=cap*min(p.dc.values()); self.budget_units=budget_units
        self.direct=np.zeros((ny,nx)); self.used=0.
        yy,xx=np.mgrid[-ny+1:ny,-nx+1:nx]
        self.kernel=p.eta*(1+p.beta)*np.exp(-(xx**2+yy**2)/(2*p.sigma_px**2))
        self.kernel[ny-1,nx-1]=1.
    def upper(self,direct):
        return np.maximum(fftconvolve(direct,self.kernel,mode='same'),0.)
    def preview(self,pts,dwell):
        a=np.asarray(pts)
        if a.ndim!=2 or a.shape[1]!=2 or len(a)==0 or not np.isfinite(a).all() or not np.equal(a,np.floor(a)).all():raise DoseRejected('invalid coordinates')
        a=a.astype(int); x,y=a.T
        if np.any((x<0)|(x>=self.nx)|(y<0)|(y>=self.ny)):raise DoseRejected('out of bounds')
        d=np.broadcast_to(np.asarray(dwell,float),(len(a),))
        if not np.isfinite(d).all() or np.any((d<=0)|(d>1)):raise DoseRejected('invalid dwell')
        used=self.used+float(d.sum())
        if used>self.budget_units+1e-9:raise DoseRejected('budget exceeded')
        direct=self.direct.copy();np.add.at(direct,(y,x),d*self.p.full_dwell_dose)
        peak=float(self.upper(direct).max())
        # Small numerical reserve; fail closed, no state change on reject.
        if peak>self.limit-1e-9:raise DoseRejected(f'upper dose {peak:.8f} > cap {self.limit:.8f}')
        return direct,used,peak
    def commit(self,preview):
        self.direct,self.used,_=preview


@lru_cache(maxsize=32)
def blue_order(nx,ny,seed):
    return tuple(up._build_poisson_disk(nx,ny,nx*ny,seed))

def plan_poisson(sc,budget,seed,cap=.5):
    n=sc.nx*sc.ny; units=budget*n; gate=Gate(sc.nx,sc.ny,sc.params,cap,units)
    initial=max(6,math.ceil(units/min(1.,gate.limit/sc.params.full_dwell_dose)))
    # One deterministic nested blue-noise ordering, no specimen-derived data.
    order=blue_order(sc.nx,sc.ny,seed)
    m=min(n,initial)
    while True:
        dwell=units/m
        try:
            _,_,peak=gate.preview(order[:m],dwell)
            return order[:m],dwell,peak,initial
        except DoseRejected:
            if m==n:raise DoseRejected('full-grid equal-budget plan not feasible')
            m=min(n,max(m+1,math.ceil(m*1.1)))


def evaluate(sc,scheme,budget,seed,noise,raw_reference,cap=.5):
    base=up.Acquisition; builder=up._build_poisson_disk; native_cap=up._dose_cap_dwell
    captured={}; plan=None
    if scheme=='poisson_dose_capped':plan=plan_poisson(sc,budget,seed,cap)
    class GuardedAcq(base):
        def __init__(self,sc,rng):
            super().__init__(sc,rng); self.gate=Gate(sc.nx,sc.ny,sc.params,cap,budget*sc.nx*sc.ny); captured['a']=self
        def visit(self,pts,dwell):
            proposed=self.gate.preview(pts,dwell)
            result=super().visit(pts,dwell)
            self.gate.commit(proposed)
            return result
    try:
        up.Acquisition=GuardedAcq
        if plan is not None:
            pts,dwell,_,_=plan
            def planned(nx,ny,m,s):
                if m!=len(pts) or s!=seed:raise RuntimeError('upstream plan mismatch')
                return pts
            up._build_poisson_disk=planned;up._dose_cap_dwell=lambda sc,cap:dwell
        rows=nv.evaluate(sc,scheme,budget,seed,noise,cap,raw_reference)
    finally:
        up.Acquisition=base;up._build_poisson_disk=builder;up._dose_cap_dwell=native_cap
    a=captured['a']; peak=float(a.gate.upper(a.gate.direct).max())
    assert abs(a.gate.used-budget*sc.nx*sc.ny)<1e-8
    for r in rows:
        assert r['deposited_max_e_A2']<=peak+1e-8 and peak<=a.gate.limit
        r.update(policy='conservative_poisson' if plan else 'guarded_raster',upper_max_e_A2=peak,upper_cap_e_A2=a.gate.limit,upper_cap_ok=True,initial_poisson_points=plan[3] if plan else 0)
    return rows


def self_test():
    p=bd.DamageParams(); g=Gate(12,12,p,budget_units=15.)
    g.commit(g.preview([(5,5)],.2)); before=g.direct.copy(); used=g.used
    for pts,d in [([(5,5)],.2),([(5,6)],.35),([(-1,0)],.1),([(0.5,1)],.1),([(1,1)],float('nan')),([(1,1)],0.)]:
        try:g.preview(pts,d)
        except DoseRejected:pass
        else:raise AssertionError('invalid plan accepted')
        assert np.array_equal(before,g.direct) and g.used==used
    e=np.linspace(234,745.75,2048); y,x=np.indices((12,12)); cube=np.broadcast_to(30*(e/234)**-2,(12,12,len(e))).copy()
    for center,field in [(290,1+x/12),(410,1+y/12),(540,1+(x+y)/24),(695,1+(x>5))]:cube+=field[...,None]*12*np.exp(-((e-center)/6)**2)
    cube+=np.random.default_rng(1).normal(0,2,cube.shape)
    from benchmark_active_eels import CubeDataset
    original=up.load_dm4_cube;up.load_dm4_cube=lambda p:CubeDataset('synthetic','synthetic',cube,e,'eV')
    try:sc=up.Scenario('synthetic','synthetic',Path('unused'),None,'synthetic',3,p)
    finally:up.load_dm4_cube=original
    # Check bound independently against direct pairwise kernel and upstream history.
    gate=Gate(12,12,p); pts=np.array([[4,4],[4,5],[4,4],[5,5]]); dwell=np.array([.03,.04,.02,.05]); cand=gate.preview(pts,dwell);gate.commit(cand)
    gy,gx=np.indices((12,12));r2=(gx[...,None]-pts[:,0])**2+(gy[...,None]-pts[:,1])**2
    exact=np.where(r2==0,1.,p.eta*(1+p.beta)*np.exp(-r2/(2*p.sigma_px**2)))@(dwell*p.full_dwell_dose)
    assert np.allclose(exact,gate.upper(gate.direct),atol=1e-10)
    sim=bd.DamageSimulator(sc.pristine,e,p,np.random.default_rng(3));sim.measure(pts[:,0],pts[:,1],dwell)
    assert np.all(sim.deposited_dose_map()<=exact+1e-10)
    starts=np.r_[0,np.cumsum(dwell+p.overhead)[:-1]]
    # Fresh simulator: compare actual per-visit effective pre-dose + own dose with full upper map.
    fresh=bd.DamageSimulator(sc.pristine,e,p,np.random.default_rng(3)); pre=fresh._pre_dose(pts[:,0],pts[:,1],starts,dwell*p.full_dwell_dose)
    assert np.all(pre+dwell*p.full_dwell_dose<=exact[pts[:,1],pts[:,0]]+1e-10)
    rows=[]
    for b in (.02,.1):
        for s in ('low_dwell_raster','poisson_dose_capped'):
            for noise in (0.,3.):rows+=evaluate(sc,s,b,0,noise,cube)
    print(json.dumps({'self_test':'PASS','rejection_cases':6,'synthetic_acquisitions':8,'paired_reconstructions':len(rows),'rows':rows},indent=2))


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');ap.add_argument('--data-root',type=Path);ap.add_argument('--out-dir',type=Path);ap.add_argument('--threads',type=int,default=4);ap.add_argument('--budgets',nargs='+',type=float,default=[.01,.02,.05,.10]);ap.add_argument('--read-noise',nargs='+',type=float,default=[0.,3.,6.]);ap.add_argument('--seeds',nargs='+',type=int,default=[0,1,2,3,4]);a=ap.parse_args()
    if a.threads<1 or any(not 0<b<=.1 for b in a.budgets) or any(not math.isfinite(v) or v<0 for v in a.read_noise) or min(a.seeds)<0 or any(len(set(v))!=len(v) for v in (a.budgets,a.read_noise,a.seeds)):ap.error('invalid parameters')
    with threadpool_limits(limits=a.threads):
        if a.self_test:self_test();return
        if not a.data_root or not a.out_dir:ap.error('data-root and out-dir required')
        a.out_dir.mkdir(parents=True,exist_ok=False); rows=[]; scenarios=[]
        for sid,name in nv.FILES.items():
            path=a.data_root/'held_out'/name;sc=up.Scenario(str(sid),name,path,None,'exploratory',3,bd.DamageParams());scenarios.append((sc,up.load_dm4_cube(path).cube,nv.sha(path)))
        protocol={'scope':'Conservative model-only pre-acquisition gate; equal-budget guarded raster and increased-coverage Poisson, exploratory replay, no hardware safety guarantee.', 'source_hashes':{str(p.relative_to(nv.ROOT)):nv.sha(p) for p in [nv.ROOT/'scripts/damage_aware_scan_benchmark.py',nv.ROOT/'scripts/compare_non_raster_scans.py',nv.ROOT/'scripts/benchmark_active_eels.py',nv.ROOT/'src/beam_damage.py',nv.ROOT/'src/sei_physics.py',Path(nv.__file__),Path(__file__)]},'python':platform.python_version(),'sources':[{'id':sc.key,'sha256':h,'info':sc.info(),'damage_parameters':sc.params.__dict__} for sc,_,h in scenarios],'budgets':a.budgets,'read_noise':a.read_noise,'seeds':a.seeds,'cap_fraction':.5,'noise_and_reconstruction':'Same as moha_upstream_noise_validation.py. Same acquisition per pair. Poisson point count increased by 10% steps, not optimized. No scout/multipass changes. Conservative worst-case transient kernel; no physical calibration.'}
        (a.out_dir/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf8')
        import csv
        with (a.out_dir/'trials.csv').open('w',newline='',encoding='utf8') as f:
            w=None
            for sc,raw,_ in scenarios:
                for b in a.budgets:
                    for noise in a.read_noise:
                        for seed in a.seeds:
                            for scheme in ('low_dwell_raster','poisson_dose_capped'):
                                pair=evaluate(sc,scheme,b,seed,noise,raw)
                                if w is None:w=csv.DictWriter(f,fieldnames=list(pair[0]));w.writeheader()
                                w.writerows(pair);f.flush();rows.extend(pair);print(f'{len(rows)//2}: {sc.key} {b:g} {noise:g} {seed} {scheme} upper={pair[0]["upper_max_e_A2"]:.4f} signed={pair[1]["cube_rel_l2_pct"]:.3f}%',flush=True)
        groups=defaultdict(list)
        for r in rows:groups[(r['scenario'],r['budget'],r['read_noise_e'],r['policy'],r['mode'])].append(r)
        summary=[]
        for (sid,b,n,s,m),g in sorted(groups.items()):summary.append(dict(scenario=sid,budget=b,read_noise_e=n,policy=s,mode=m,n=len(g),mean_cube_error_pct=float(np.mean([r['cube_rel_l2_pct'] for r in g])),mean_recorded_error_pct=float(np.mean([r['cube_rel_l2_recorded_reference_pct'] for r in g])),mean_C_K_r=float(np.mean([r['C_K_r'] for r in g])),mean_chem_r=float(np.mean([r['chem_r'] for r in g])),mean_unique_pixels=float(np.mean([r['unique_pixels'] for r in g])),max_upper_e_A2=max(r['upper_max_e_A2'] for r in g),all_upper_cap_ok=all(r['upper_cap_ok'] for r in g)))
        nv.write_csv(a.out_dir/'summary.csv',summary);print(f'COMPLETE: {len(rows)//2} acquisitions, {len(rows)} paired reconstructions')
if __name__=='__main__':main()
