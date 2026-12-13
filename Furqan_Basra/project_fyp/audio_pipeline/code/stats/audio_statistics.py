"""Patient-level statistics for the audio 4-way comparison (teacher, FP32 student, ternary student).

    python audio_statistics.py ../audio/output_of_runnings

Reads the per-fold patient ledgers (fold_*_oof.json) and prints, per model: macro-F1 with a 95 % bootstrap
interval (5,000 patient resamples), accuracy, pneumonia recall with a Wilson 95 % interval, expected
calibration error (10 bins) and, per pair of models, the exact McNemar test and a paired-bootstrap interval of
the macro-F1 difference. NumPy only. The INT8 run has no patient ledger, so it is skipped.
"""
import json, glob, sys, math, random
import numpy as np
B = sys.argv[1]
runs = {
 "teacher": sorted(glob.glob(B+"/fyp_audio_mamba3_complete_results_12_6_9_22_pm_v3_run15/**/fold_*_oof.json", recursive=True)),
 "fp32": sorted(glob.glob(B+"/stage5_output_distilation/**/fold_*_oof.json", recursive=True)),
 "int8": sorted(glob.glob(B+"/stage5b_part1_int8_ptq_5fold_results_2026_12_07_21_07/**/*.json", recursive=True)),
 "ternary": sorted(glob.glob(B+"/stage5b_part2_ternary_1_58bit_5fold_results_2026_12_09_09_59/fold_*_ternary_oof.json")),
}
def load(files):
    rows={}
    for f in files:
        d=json.load(open(f))
        if not isinstance(d,dict) or "patient_ledger" not in d: continue
        for r in d["patient_ledger"]:
            rows[(r.get("hospital"),str(r["patient_id"]))]=(r["true_label"],np.array(r["probs"]))
    return rows
def mf1(y,p):
    fs=[]
    for c in range(3):
        tp=np.sum((p==c)&(y==c)); fp=np.sum((p==c)&(y!=c)); fn=np.sum((p!=c)&(y==c))
        fs.append(0 if tp==0 else 2*tp/(2*tp+fp+fn))
    return np.mean(fs)
def wilson(k,n,z=1.96):
    p=k/n; c=(p+z*z/(2*n))/(1+z*z/n); h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n); return c-h,c+h
data={}
for name,files in runs.items():
    rows=load(files)
    if not rows: print(name,"no ledger",len(files)); continue
    keys=sorted(rows); y=np.array([rows[k][0] for k in keys]); P=np.stack([rows[k][1] for k in keys]); p=P.argmax(1)
    data[name]=(keys,y,P,p)
    rng=np.random.default_rng(0); bs=[]
    for _ in range(5000):
        i=rng.integers(0,len(y),len(y)); bs.append(mf1(y[i],p[i]))
    conf=P.max(1); corr=(p==y); ece=0
    for lo in np.linspace(0,1,11)[:-1]:
        m=(conf>lo)&(conf<=lo+0.1)
        if m.any(): ece+=m.mean()*abs(corr[m].mean()-conf[m].mean())
    k=int(np.sum((y==2)&(p==2))); n=int(np.sum(y==2))
    print(f"{name}: n={len(y)} macroF1={mf1(y,p):.4f} CI95=[{np.percentile(bs,2.5):.3f},{np.percentile(bs,97.5):.3f}] acc={corr.mean():.4f} pneu={k}/{n} wilson=[{wilson(k,n)[0]:.3f},{wilson(k,n)[1]:.3f}] ECE10={ece:.3f} meanconf={conf.mean():.3f}")
def mcnemar(a,b):
    ka,ya,_,pa=data[a]; kb,yb,_,pb=data[b]
    ia={k:i for i,k in enumerate(ka)}; common=[k for k in kb if k in ia]
    ca=np.array([pa[ia[k]]==ya[ia[k]] for k in common]); cb=np.array([pb[kb.index(k)]==yb[kb.index(k)] for k in common])
    b01=int(np.sum(ca&~cb)); b10=int(np.sum(~ca&cb)); n=b01+b10
    from math import comb
    pval=min(1,2*sum(comb(n,i) for i in range(0,min(b01,b10)+1))/2**n) if n else 1
    # paired bootstrap of macro-F1 difference
    ya_=np.array([ya[ia[k]] for k in common]); pa_=np.array([pa[ia[k]] for k in common]); pb_=np.array([pb[kb.index(k)] for k in common])
    rng=np.random.default_rng(1); ds=[]
    for _ in range(5000):
        i=rng.integers(0,len(common),len(common)); ds.append(mf1(ya_[i],pb_[i])-mf1(ya_[i],pa_[i]))
    print(f"{b} vs {a}: common={len(common)} only_{a}_right={b01} only_{b}_right={b10} exact McNemar p={pval:.3f} dMacroF1 CI95=[{np.percentile(ds,2.5):.3f},{np.percentile(ds,97.5):.3f}]")
for a,b in [("teacher","ternary"),("fp32","ternary"),("teacher","fp32")]:
    if a in data and b in data: mcnemar(a,b)
