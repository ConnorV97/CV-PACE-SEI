#!/usr/bin/env python3
"""Read-only audit of frozen crossed-replay evidence. No hardware or policy tuning."""
import argparse,csv,hashlib,json,math
from pathlib import Path
from collections import defaultdict

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def audit(root,evidence):
    proto=json.loads((evidence/'protocol.json').read_text()); rows=list(csv.DictReader((evidence/'trials.csv').open(newline='',encoding='utf8'))); decisions=list(csv.DictReader((evidence/'decisions.csv').open(newline='',encoding='utf8')))
    for f,h in proto['source_sha256'].items():
        if digest(root/f)!=h:raise ValueError('source hash mismatch: '+f)
    for f,h in [('docs/moha/pass_policy/pilot_damage_trials.csv',proto['pilot_sha256']),('docs/moha/final_evidence/moha_unified_calibration/model.json',proto['model_sha256'])]:
        if digest(root/f)!=h:raise ValueError('frozen artifact mismatch: '+f)
    def key(r):return (r['cube'],r['twin'],float(r['budget']),float(r['noise_e']),int(r['seed']))
    groups=defaultdict(dict)
    for r in rows:
        k=key(r); a=r['arm']
        if a in groups[k]:raise ValueError('duplicate arm')
        if not math.isfinite(float(r['cube_error_pct'])) or float(r['cube_error_pct'])<0:raise ValueError('invalid error')
        if abs(float(r['spent'])-float(r['requested']))>1e-8:raise ValueError('per-arm budget mismatch')
        if r['twin']=='damage' and (r['upper_ok']!='True' or not float(r['deposited_e_A2'])<=float(r['upper_e_A2'])+1e-8 or not float(r['upper_e_A2'])<=float(r['limit_e_A2'])):raise ValueError('dose constraint mismatch')
        groups[k][a]=r
    expected={(c,t,.01,n,s) for c in ('964','1385') for t in ('damage','static') for n in (0.,3.) for s in (30,31,32)}
    if set(groups)!=expected or len(rows)!=120 or len(decisions)!=24 or {key(r) for r in decisions}!=expected:raise ValueError('incomplete crossed evidence')
    max_range=0.
    for k,g in groups.items():
        if set(g)!={'raster','uniform4','scout','multipass','poisson'}:raise ValueError('missing arm')
        sp=[float(r['spent']) for r in g.values()]; max_range=max(max_range,max(sp)-min(sp))
        if max(sp)-min(sp)>1e-8:raise ValueError('cross-arm absolute dwell mismatch')
    for d in decisions:
        g=groups[key(d)];
        for arm_col,err_col in [('configuration_arm','configuration_error_pct'),('selected_arm','policy_error_pct'),('previous_arm','old_policy_error_pct')]:
            if abs(float(g[d[arm_col]]['cube_error_pct'])-float(d[err_col]))>1e-9:raise ValueError('decision does not match fixed arm')
        if abs(float(g['raster']['cube_error_pct'])-float(d['raster_error_pct']))>1e-9:raise ValueError('raster mismatch')
    return {'status':'PASS','source_hashes':len(proto['source_sha256']),'acquisitions':len(rows),'matched_conditions':len(decisions),'damage_rows':sum(r['twin']=='damage' for r in rows),'max_cross_arm_dwell_difference':max_range,'max_per_arm_budget_error':max(abs(float(r['spent'])-float(r['requested'])) for r in rows),'scope':'recorded output audit; no hardware validation'}
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2]);p.add_argument('--evidence',type=Path);a=p.parse_args();print(json.dumps(audit(a.root,a.evidence or a.root/'docs/moha_audit/crossed'),indent=2))
