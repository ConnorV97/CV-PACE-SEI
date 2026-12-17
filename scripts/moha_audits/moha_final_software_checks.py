#!/usr/bin/env python3
"""Additive synthetic software checks; does not modify the frozen implementation."""
import sys,json,numpy as np
from pathlib import Path
from types import SimpleNamespace
ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / 'src', ROOT / 'src/adaptive_dose', ROOT / 'plugins/edmore'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import moha_unified_policy as u

def main():
    out={};nx=ny=40;idx=u.blue_order(nx,ny,30)[:46];obs=np.zeros(nx*ny,bool);obs[idx]=True
    miss=next(ids for y in range(1,ny-1) for x in range(1,nx-1) if not obs[ids:=np.array([y*nx+x,y*nx+x+1,(y+1)*nx+x,(y+1)*nx+x+1])].any())
    truth=np.ones((nx*ny,1));truth[miss]=2.;rp=SimpleNamespace(nx=nx,ny=ny,npix=nx*ny);fit=u.interpolate(rp,idx,truth[idx]);assert np.allclose(fit,1)
    out['localized_inclusion']={'scope':'constructed noiseless geometry failure, not a recorded specimen','sampled_pixels':len(idx),'total_pixels':nx*ny,'inclusion_pixels':miss.tolist(),'sampled_inclusion_pixels':int(obs[miss].sum()),'true_inclusion_mean':float(truth[miss].mean()),'reconstructed_inclusion_mean':float(fit[miss].mean())}
    try:u.interpolate(rp,np.array([0,1,2]),np.ones((3,1)));raise AssertionError('collinear accepted')
    except ValueError:out['collinear_tps']='PASS: rejected'
    v=u.v;original=v.scan_coupling.load_cube;noise=v.replay.READ_NOISE_E
    try:
        v.scan_coupling.load_cube=lambda _:dict(name='zero',energy=np.linspace(250,350,128),cube=np.zeros((40,40,128)),gain=2.,pixel_nm=3.,dwell_s=.002);v.replay.READ_NOISE_E=3.;out['actual_static_replay_noise']=[]
        for k in (1,2,4,8):
            rp=v.replay.Replay('zero',.5,.5,seed=71);b=rp.budget
            for _ in range(k):rp.acquire(np.full(rp.npix,b/rp.npix/k))
            sd=float(rp.measured().std());expected=3*np.sqrt(k);assert np.all(rp.reads==k) and abs(sd/expected-1)<.015
            out['actual_static_replay_noise'].append(dict(readouts=k,measured_sd=sd,expected_sd=float(expected)))
    finally:v.scan_coupling.load_cube=original;v.replay.READ_NOISE_E=noise
    out['status']='PASS';print(json.dumps(out,indent=2))
if __name__=='__main__':main()
