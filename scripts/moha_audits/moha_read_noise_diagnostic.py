"""Matched-seed dense raster clipping audit; exploratory static replay only.
Does not change the prior benchmark or implement the consolidated damage model.
Noise is additional hypothetical Gaussian noise in estimated electron units.
Run on the original contribution checkout, not on a modified upstream checkout.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, platform
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
MODES = ('raw_legacy_clip','raw_signed','PCA8_legacy_clip',
         'PCA8_clip_fit_signed_output','PCA8_signed_fit_clip_output',
         'PCA8_signed_fit_signed_output')

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def simulate(flat,p,gain,seed,nx,noise):
    # Matches moha_equal_dose.thin for its legacy clipped output; same binomial
    # and Gaussian draw shared by all treatment arms. Retain signed observation.
    n = np.floor(np.maximum(flat,0.)/gain).astype(np.int64)
    obs = np.empty(flat.shape,dtype=float)
    for i,counts in enumerate(n):
        rng=np.random.default_rng(np.random.SeedSequence([seed,i//nx,i%nx]))
        k=(rng.poisson(counts.astype(float)*p) if np.any(counts>1_000_000_000)
           else rng.binomial(counts,p)).astype(float)
        if noise>0:
            k += rng.normal(0.,noise*np.sqrt(1.-p),size=counts.shape)
        obs[i] = k*gain/p
    return obs

def pca_fit(obs,seed):
    model=PCA(n_components=min(8,obs.shape[0]-1,obs.shape[1]),
              svd_solver='randomized',random_state=seed)
    return model.inverse_transform(model.fit_transform(obs))

def metrics(truth,recon):
    gt=truth.sum(-1); pred=recon.sum(-1); diff=pred-gt
    span=float(np.ptp(gt)); norm=float(np.linalg.norm(truth))
    return dict(cube_relative_l2=float(np.linalg.norm(recon-truth)/norm),
                map_nrmse=float(np.sqrt(np.mean(diff**2))/span) if span else None,
                map_pearson_r=float(np.corrcoef(gt,pred)[0,1]) if gt.std()>0 and pred.std()>0 else None,
                map_mean_bias_adu=float(diff.mean()),
                map_mean_bias_relative=float(diff.mean()/gt.mean()) if gt.mean()!=0 else None,
                negative_fraction=float((recon<0).mean()))

def run_case(cube,sid,gain,budget,noise,seed):
    ny,nx,nch=cube.shape; flat=cube.reshape(-1,nch); n=len(flat)
    p=round(budget*n)/n
    if not 0<p<1 or not np.isfinite(flat).all() or np.linalg.norm(flat)==0 or gain<=0:
        raise ValueError('Invalid budget, reference or gain')
    signed=simulate(flat,p,gain,seed,nx,noise)
    clipped=np.maximum(signed,0.)
    pc=pca_fit(clipped,seed); ps=pca_fit(signed,seed)
    arms=(clipped,signed,np.maximum(pc,0.),pc,np.maximum(ps,0.),ps)
    floor=gain*noise*np.sqrt(1-p)/(p*np.sqrt(2*np.pi))
    return [dict(dataset=sid,budget=budget,actual_dwell_fraction=p,noise_e=noise,seed=seed,mode=mode,
                 estimated_gain_adu_per_e=gain,zero_signal_clipping_floor_adu_per_channel=floor,
                 raw_clipping_added_adu_per_pixel=float((clipped-signed).sum(-1).mean()),
                 **metrics(flat,rec)) for mode,rec in zip(MODES,arms)]

def synthetic():
    rng=np.random.default_rng(104)
    y,x=np.indices((12,12)); e=np.linspace(0,1,64)
    cube=(3.+(x[...,None]+1)*4*np.exp(-((e-.4)/.09)**2)
          +(y[...,None]+1)*3*np.exp(-((e-.72)/.05)**2))
    cube+=rng.normal(0,2,cube.shape)
    return cube

def self_test():
    rng=np.random.default_rng(3); gain=2.3; p=.01; noise=3.
    sample=rng.normal(0,noise*np.sqrt(1-p),200000)*gain/p
    expected=gain*noise*np.sqrt(1-p)/(p*np.sqrt(2*np.pi))
    empirical=np.maximum(sample,0.).mean()
    assert abs(empirical/expected-1)<.02
    assert abs(sample.mean())<.02*expected
    cube=synthetic()
    z=run_case(cube,'synthetic',gain,.01,0.,3)
    assert z[0]['cube_relative_l2']==z[1]['cube_relative_l2']
    assert z[2]['cube_relative_l2']==z[4]['cube_relative_l2']
    a=run_case(cube,'synthetic',gain,.01,3.,3)
    b=run_case(cube,'synthetic',gain,.01,3.,3)
    assert a==b and a[0]['raw_clipping_added_adu_per_pixel']>0
    assert all(np.isfinite(r['cube_relative_l2']) for r in a)
    print(json.dumps(dict(self_test='PASS',zero_signal_expected_clipping_floor=expected,
          zero_signal_empirical_clipping_floor=empirical,synthetic_1pct_noise3=a),indent=2))

def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--self-test',action='store_true');g.add_argument('--synthetic',action='store_true')
    g.add_argument('--held-out',nargs='+',type=int,choices=[1385,1422])
    p.add_argument('--budgets',nargs='+',type=float,default=[.01,.02,.05,.10])
    p.add_argument('--read-noise',nargs='+',type=float,default=[0.,3.,6.])
    p.add_argument('--seeds',nargs='+',type=int,default=[3,7,42,101,2026])
    p.add_argument('--out-dir',type=Path)
    p.add_argument('--threads',type=int,default=4)
    a=p.parse_args()
    if a.threads<1 or any(not np.isfinite(x) or not 0<x<1 for x in a.budgets) or any(not np.isfinite(x) or x<0 for x in a.read_noise) or min(a.seeds)<0:
        p.error('Invalid parameters')
    if any(len(x)!=len(set(x)) for x in (a.budgets,a.read_noise,a.seeds,a.held_out or [])):
        p.error('Duplicate parameters')
    with threadpool_limits(limits=a.threads):
        if a.self_test: self_test();return
        if a.out_dir is None:p.error('--out-dir required')
        sources=[]; data=[]
        if a.synthetic:data=[('synthetic',synthetic(),2.3)]
        else:
            # Original repository loader and gain estimate, reused without modification.
            import moha_adaptive_dwell as ad
            for sid in a.held_out:
                paths=list((ROOT/'data/held_out').glob(f'id{sid}_*.dm4'))
                if len(paths)!=1:raise ValueError(f'Expected exactly one DM4 for {sid}: {paths}')
                ds=ad.base.load_dm4_cube(paths[0]);cube=np.asarray(ds.cube,float)
                if ds.energy_units.lower()!='ev':raise ValueError('Expected eV axis')
                gain=ad.gain_estimate(cube,np.asarray(ds.energy_axis,float))
                sources.append(dict(id=sid,filename=paths[0].name,sha256=sha(paths[0]),shape=list(cube.shape),gain=gain))
                data.append((str(sid),cube,gain))
        out=a.out_dir.resolve();out.mkdir(parents=True,exist_ok=False);rows=[]
        for sid,cube,gain in data:
            for budget in a.budgets:
                for noise in a.read_noise:
                    for seed in a.seeds: rows+=run_case(cube,sid,gain,budget,noise,seed)
                    print(f'{sid} budget={budget:.2%} noise={noise:g} complete',flush=True)
                    write_csv(out/'trials.csv',rows)
        groups={}
        for r in rows:groups.setdefault((r['dataset'],r['budget'],r['noise_e'],r['mode']),[]).append(r)
        summary=[]
        for (sid,budget,noise,mode),rs in groups.items():
            row=dict(dataset=sid,budget=budget,noise_e=noise,mode=mode,seeds=len(rs))
            for key in ('cube_relative_l2','map_nrmse','map_mean_bias_relative','raw_clipping_added_adu_per_pixel'):
                values=[r[key] for r in rs if r[key] is not None]
                row[key+'_mean']=float(np.mean(values)) if values else None
            summary.append(row)
        write_csv(out/'summary.csv',summary)
        assert len(rows)==len(data)*len(a.budgets)*len(a.read_noise)*len(a.seeds)*len(MODES)
        (out/'protocol.json').write_text(json.dumps(dict(scope=__doc__,sources=sources,seed_list=a.seeds,budgets=a.budgets,read_noise_e=a.read_noise,modes=MODES,python=platform.python_version(),script_sha256=sha(__file__),limitations='Signed output is a diagnostic, not necessarily physical signal. Original noisy reference reused; negative input clipped before thinning in all arms. No damage or hardware calibration. Same acquisitions, six postprocessing treatments.'),indent=2),encoding='utf8')
        print(f'Saved {out}: {len(rows)} evaluations (paired postprocessing, not independent acquisitions)',flush=True)
if __name__=='__main__':main()
