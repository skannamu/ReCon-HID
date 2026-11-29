# G0 diagnostic (2026-11-29): RF predict_proba with n_jobs=4 jitters at ulp level; n_jobs=1 is deterministic.
# Run with run_env.sh and PYTHONPATH including this repo. Uses the A2_G0 model of test_p004__cal_p015 GR RF.
import sys, numpy as np, joblib
sys.argv=['x']
from transfer import runner as R
from src.coevolution_v9.hardened_trainer import _load_frozen_normal_splits
from src.journal_extension import detector_baselines as db
split='test_p004__cal_p015'
info=R.split_inputs(split)
tr,cal,test=_load_frozen_normal_splits(dataset_root=R.NORMAL_ROOT, manifest_path=info['normal_manifest'], parent_split_manifest=info['role'])
train,_=db._balance_normal_train(tr, seed=R.PILOT_SEED); nz=db._fit_normalizer(train)
xt=db._full_features(test,nz)
d='/home/js/reconhid_claude_workspace/working/outputs/JISA_V2_20261130/A2_G0/'+split+'/ablation__guided_window_random_parent/random_forest/seed20261107/'
m=joblib.load(d+'model.joblib'); sc=np.load(d+'scores.npz'); thr=float(sc['thresholds'][0])
ai=list(m.classes_).index(1)
runs=[]
for nj in (4,4,4,4,4,1,1):
    m.n_jobs=nj; runs.append(m.predict_proba(xt)[:,ai])
p4=runs[:5]; p1=runs[5:]
print('n_test',len(xt),'saved==run0', np.array_equal(sc['test'],p4[0]))
print('n_jobs=4 runs pairwise identical:', [np.array_equal(p4[0],x) for x in p4[1:]], 'max ulp-level diff', max(np.abs(p4[0]-x).max() for x in p4[1:]))
print('n_jobs=1 runs identical:', np.array_equal(p1[0],p1[1]))
print('windows >thr per run (n_jobs=4):', [int((x>thr).sum()) for x in p4+[sc['test']]], 'n_jobs=1:', int((p1[0]>thr).sum()))
print('ledger fpr*n =', 0.12825312481130366*len(xt), ' new =', 0.1281927419841797*len(xt))
print('windows within 1e-15 of thr:', int((np.abs(p1[0]-thr)<1e-15).sum()))
