from pathlib import Path
import numpy as np,json,csv,hashlib
ROOT=Path(__file__).resolve().parent
B=ROOT.parents[1]/'full_classification_run'
classes=json.loads((B/'data/complete.json').read_text())['classes']
y=np.load(B/'data/test_y.npy',mmap_mode='r');ids=np.load(B/'data/test_row_id.npy',mmap_mode='r')
assert len(y)==6764395 and np.array_equal(ids,np.arange(len(y)))
rows=[];context=[];checks={};paths=[B/'data/test_y.npy',B/'data/test_row_id.npy',B/'data/validation_y.npy',B/'data/validation_row_id.npy']
for model in ['Random_Forest','1D-CNN','XGBoost']:
 d=B/'results'/model;ev=json.loads((d/'evaluation.json').read_text())['test'];p=np.load(d/'test_predictions.npy',mmap_mode='r');s=np.load(d/'test_scores.npy',mmap_mode='r')
 assert p.shape==y.shape and s.shape==(len(y),8)
 cm=np.zeros((8,8),dtype=np.int64); mismatch=0; ties=0
 for a in range(0,len(y),65536):
  yy=np.array(y[a:a+65536],dtype=np.int64);pp=p[a:a+65536];ss=s[a:a+65536]
  assert np.isfinite(ss).all(); bad=ss.argmax(1)!=pp; mismatch+=int(bad.sum()); ties+=int((bad & (ss[np.arange(len(pp)),pp]==ss.max(1))).sum())
  cm+=np.bincount(yy*8+pp,minlength=64).reshape(8,8)
 assert np.array_equal(cm,ev['confusion_matrix'])
 assert list(ev['per_class'])==classes
 for k in [1,7]:
  tp=int(cm[k,k]);support=int(cm[k].sum());fp=int(cm[:,k].sum()-tp);fn=support-tp
  precision=tp/(tp+fp) if tp+fp else 0.;recall=tp/support;f1=2*tp/(2*tp+fp+fn)
  assert np.allclose([precision,recall,f1],[ev['per_class'][classes[k]][v] for v in ['precision','recall','f1']])
  rows.append(dict(model=model,attack_class=classes[k],true_test_records=support,true_positives=tp,false_positives=fp,false_negatives=fn,precision=precision,recall=recall,f1=f1,never_predicts_class=tp+fp==0))
 context.append(dict(model=model,test_accuracy=ev['accuracy'],macro_f1=ev['macro_f1']))
 checks[model]={'score_argmax_mismatches':mismatch,'mismatches_tied_at_saved_precision':ties,'recomputed_confusion_matches_saved':True,'records':len(y)}
 paths.extend([d/'evaluation.json',d/'test_predictions.npy',d/'test_scores.npy'])
v=np.load(B/'models/checkpoints/Random_Forest_trees/validation_mean.npy',mmap_mode='r');vp=np.load(B/'results/Random_Forest/validation_predictions.npy',mmap_mode='r');vy=np.load(B/'data/validation_y.npy',mmap_mode='r');vc=np.zeros((8,8),dtype=np.int64)
assert v.shape==(len(vy),8)
for a in range(0,len(vy),65536):
 ss=v[a:a+65536];pp=vp[a:a+65536];assert np.isfinite(ss).all(); bad=ss.argmax(1)!=pp; mismatch+=int(bad.sum()); ties+=int((bad & (ss[np.arange(len(pp)),pp]==ss.max(1))).sum())
 vc+=np.bincount(np.array(vy[a:a+65536],dtype=np.int64)*8+pp,minlength=64).reshape(8,8)
assert np.array_equal(vc,json.loads((B/'results/Random_Forest/evaluation.json').read_text())['validation']['confusion_matrix'])
for name,data in [('rare_attack_comparison',rows),('overall_context',context)]:
 with (ROOT/(name+'.csv')).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
def table(data):
 keys=list(data[0]);return '| '+' | '.join(keys)+' |\n| '+' | '.join(['---']*len(keys))+' |\n'+'\n'.join('| '+' | '.join(f'{r[k]:.4f}' if isinstance(r[k],float) else str(r[k]) for k in keys)+' |' for r in data)
text='# Rare-attack detection on the held-out test set\n\n'+table(rows)+'\n\n## Overall context\n\n'+table(context)+'\n\nExact integer counts were recomputed from saved predictions aligned with test_y.npy, not inferred from rounded metrics. Decimal metrics are rounded only in this Markdown table. FP means any other true class predicted as the named attack, not only benign false alarms.\n\n'
for cl in [classes[1],classes[7]]:
 subset=[r for r in rows if r['attack_class']==cl];best=max(subset,key=lambda r:r['true_positives']);rf=subset[0]
 text+=f"{cl}: {best['model']} catches the most: {best['true_positives']} of {best['true_test_records']}. Compared with Random Forest, the difference is {best['true_positives']-rf['true_positives']:+d} true detections and {best['false_positives']-rf['false_positives']:+d} false positives.\n\n"
text+='## Comparability\n\nAll three have 6,764,395 predictions. Score argmax agreement is recorded in verification.json; float32 rounding can create ties. Confusion matrices recomputed against the same test_y.npy match every saved test count. test_row_id.npy is exactly 0 through 6,764,394. The shared preparation/evaluator orders original test rows by file_row_number; RF disk aggregation, CNN recovery and XGBoost call that evaluator. Classes are '+', '.join(classes)+'. These checks support comparability within the saved experiment. Prediction files do not embed independent per-model row IDs; alignment is supported by source-code provenance and exact recomputation, not an independent per-model row-ID manifest.\n\n'
text+='## Threshold follow-up availability — no tuning performed\n\nShared labels: '+str(B/'data/validation_y.npy')+' and '+str(B/'data/test_y.npy')+'. Corresponding row identities: validation_row_id.npy and test_row_id.npy in the same data folder.\n\nRF validation scores: '+str(B/'models/checkpoints/Random_Forest_trees/validation_mean.npy')+' (shape 5,411,516 x 8); all argmax predictions and its recomputed validation matrix match. RF test scores: '+str(B/'results/Random_Forest/test_scores.npy')+'. RF threshold follow-up is feasible from saved scores without retraining.\n\nCNN test scores: '+str(B/'results/1D-CNN/test_scores.npy')+'. XGBoost test scores: '+str(B/'results/XGBoost/test_scores.npy')+'. Their validation_predictions.npy contain hard labels only; aligned validation per-class scores were not found in full_classification_run. The shared evaluator saves scores only for test. Therefore a three-model validation-based threshold study cannot proceed from the current saved outputs alone. It would require new validation inference from saved models (not done here), not necessarily retraining. Stopped after this comparison; no thresholds selected or tested.\n'
(ROOT/'findings.md').write_text(text,encoding='utf-8')
(ROOT/'verification.json').write_text(json.dumps({'checks':checks,'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}},indent=2))
print(json.dumps(rows,indent=2));print(json.dumps(context,indent=2))

