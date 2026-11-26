import os
os.environ['OMP_NUM_THREADS']='2';os.environ['MKL_NUM_THREADS']='2';os.environ['OPENBLAS_NUM_THREADS']='2'
from pathlib import Path
import sys,json,time,ctypes,hashlib
import numpy as np
ROOT=Path(os.environ['CICIOT_FULL_ROOT']);BENCH=ROOT.parent

CLASSES=['BENIGN','BRUTE FORCE','DDOS','DOS','MIRAI','RECON','SPOOFING','WEB ATTACK']
SIZES={'training':21646064,'validation':5411516,'test':6764395}
FEATURES=json.loads((BENCH/'outputs/audit_protocol.json').read_text())['features']
for name in ['data','models','results','figures','logs']:(ROOT/name).mkdir(exist_ok=True,parents=True)
def log(s):print(time.strftime('%Y-%m-%d %H:%M:%S'),s,flush=True)
def save(path,obj):Path(path).write_text(json.dumps(obj,indent=2,default=str),encoding='utf-8')
def digest(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def lit(s):return "'"+str(s).replace("'","''")+"'"
def q(s):return '"'+s.replace('"','""')+'"'
def array(part,what='X',scaled=False):return np.load(ROOT/'data'/f'{part}_{"scaled" if scaled and what=="X" else what}.npy',mmap_mode='r')
def batches(part,scaled=False,size=65536):
    X=array(part,scaled=scaled);y=array(part,'y')
    for a in range(0,len(y),size):yield a,X[a:a+size],y[a:a+size]
class Memory(ctypes.Structure):
    _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ['total','available','pt','pa','vt','va','ext']]
def ram():
    m=Memory();m.length=ctypes.sizeof(m);ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m));return m.total,m.available

def prepare():
    import duckdb,joblib
    from sklearn.preprocessing import StandardScaler
    if (ROOT/'data/complete.json').exists():log('Using verified full-data cache');return
    ids=json.loads((BENCH/'outputs/source_identity.json').read_text());hashes={}
    for key in ['train','test']:
        path=Path(ids[key]['path']);hashes[str(path)]=digest(path);assert hashes[str(path)]==ids[key]['sha256']
    manifest=BENCH/'outputs/train_validation_manifest.parquet';hashes[str(manifest)]=digest(manifest)
    save(ROOT/'data/source_hashes.json',hashes)
    c=duckdb.connect();c.execute("SET memory_limit='768MB'");c.execute('SET threads=2');c.execute('SET preserve_insertion_order=false');c.execute(f'SET temp_directory={lit(ROOT/"data/spill")}')
    for part,n in SIZES.items():
        if (ROOT/'data'/f'{part}_complete.json').exists():continue
        log(f'Exporting all {n:,} {part} rows from existing membership')
        path=Path(ids['test' if part=='test' else 'train']['path'])
        X=np.lib.format.open_memmap(ROOT/'data'/f'{part}_X.npy',mode='w+',dtype='float32',shape=(n,39))
        y=np.lib.format.open_memmap(ROOT/'data'/f'{part}_y.npy',mode='w+',dtype='uint8',shape=(n,))
        row=np.lib.format.open_memmap(ROOT/'data'/f'{part}_row_id.npy',mode='w+',dtype='int64',shape=(n,))
        label='CASE s.Label '+' '.join(f'WHEN {lit(v)} THEN {i}' for i,v in enumerate(CLASSES))+' ELSE -1 END AS target'
        join='' if part=='test' else f'JOIN read_parquet({lit(manifest)}) m ON s.file_row_number=m.row_id AND m.partition={lit(part)}'
        query=f'SELECT s.file_row_number AS row_id,{",".join("s."+q(f) for f in FEATURES)},{label} FROM read_parquet({lit(path)},file_row_number=true) s {join} ORDER BY s.file_row_number'
        cursor=c.execute(query);offset=0;counts=np.zeros(8,dtype=np.int64)
        while True:
            frame=cursor.fetch_df_chunk(32)
            if not len(frame):break
            end=offset+len(frame);values=frame[FEATURES].to_numpy(dtype='float32');labels=frame.target.to_numpy()
            assert np.isfinite(values).all() and labels.min()>=0 and labels.max()<8
            X[offset:end]=values;y[offset:end]=labels;row[offset:end]=frame.row_id.to_numpy();counts+=np.bincount(labels,minlength=8);offset=end
            if offset//2000000!=(offset-len(frame))//2000000:log(f'{part}: {offset:,}/{n:,}')
        assert offset==n and (counts>0).all();X.flush();y.flush();row.flush()
        assert np.all(np.diff(row)>0)
        save(ROOT/'data'/f'{part}_complete.json',{'rows':n,'class_counts':dict(zip(CLASSES,counts.tolist()))})
        del X,y,row
    c.close();log('Fitting scaling on the entire training partition')
    scaler=StandardScaler()
    for _,X,_ in batches('training'):scaler.partial_fit(X)
    joblib.dump(scaler,ROOT/'models/scaler.joblib')
    for part,n in SIZES.items():
        log('Writing training-standardized '+part)
        out=np.lib.format.open_memmap(ROOT/'data'/f'{part}_scaled.npy',mode='w+',dtype='float32',shape=(n,39))
        for a,X,_ in batches(part):out[a:a+len(X)]=scaler.transform(X)
        out.flush();del out
    for path,h in hashes.items():assert digest(path)==h
    save(ROOT/'data/complete.json',{'source_and_manifest_hashes_unchanged':True,'sizes':SIZES,'features':FEATURES,'classes':CLASSES,'preprocessing':'All raw values finite; no imputation needed. StandardScaler fit on every training row only. No balancing or feature removal.'})

def metrics_from_cm(cm):
    cm=np.asarray(cm,dtype=np.int64);support=cm.sum(1);pred=cm.sum(0);tp=np.diag(cm);n=cm.sum()
    precision=np.divide(tp,pred,out=np.zeros(8,dtype=float),where=pred!=0);recall=tp/support
    f1=np.divide(2*precision*recall,precision+recall,out=np.zeros(8),where=(precision+recall)!=0)
    acc=float(tp.sum()/n);chance=float((support.astype(float)*pred).sum()/n**2)
    return {'records':int(n),'accuracy':acc,'macro_precision':float(precision.mean()),'macro_recall':float(recall.mean()),'macro_f1':float(f1.mean()),'weighted_f1':float((f1*support).sum()/n),'kappa':float((acc-chance)/(1-chance)),'confusion_matrix':cm.tolist(),'per_class':{cl:{'precision':float(precision[k]),'recall':float(recall[k]),'f1':float(f1[k]),'support':int(support[k])} for k,cl in enumerate(CLASSES)}}

def evaluate(model_name,predict,scaled=False):
    from sklearn.metrics import roc_auc_score,roc_curve
    result={};folder=ROOT/'results'/model_name;folder.mkdir(exist_ok=True)
    for part,n in SIZES.items():
        log(f'{model_name}: evaluating all {n:,} {part} rows')
        cm=np.zeros((8,8),dtype=np.int64);seconds=0
        predictions=np.lib.format.open_memmap(folder/f'{part}_predictions.npy',mode='w+',dtype='uint8',shape=(n,))
        scores_out=np.lib.format.open_memmap(folder/'test_scores.npy',mode='w+',dtype='float32',shape=(n,8)) if part=='test' else None
        for a,X,y in batches(part,scaled):
            t=time.perf_counter();scores=np.asarray(predict(X));seconds+=time.perf_counter()-t
            assert scores.shape==(len(y),8) and np.isfinite(scores).all()
            pred=scores.argmax(1);predictions[a:a+len(y)]=pred;cm+=np.bincount(y.astype(np.int64)*8+pred,minlength=64).reshape(8,8)
            if scores_out is not None:scores_out[a:a+len(y)]=scores
        predictions.flush();assert cm.sum()==n;result[part]=metrics_from_cm(cm);result[part]['prediction_seconds']=seconds
        if scores_out is not None:scores_out.flush();del scores_out
        del predictions
    log(model_name+': exact full-Test one-vs-rest ROC-AUC')
    scores=np.load(folder/'test_scores.npy',mmap_mode='r');y=array('test','y');aucs=[];curves={}
    for k,cl in enumerate(CLASSES):
        binary=y==k;aucs.append(float(roc_auc_score(binary,scores[:,k])));fpr,tpr,_=roc_curve(binary,scores[:,k]);ix=np.unique(np.linspace(0,len(fpr)-1,min(3000,len(fpr)),dtype=int));curves[f'fpr_{k}']=fpr[ix];curves[f'tpr_{k}']=tpr[ix]
    result['test']['auc_macro_ovr']=float(np.mean(aucs));result['test']['auc_weighted_ovr']=float(np.average(aucs,weights=np.bincount(y,minlength=8)));result['test']['auc_by_class']=dict(zip(CLASSES,aucs))
    np.savez_compressed(folder/'roc_plot_points.npz',**curves)
    save(folder/'evaluation.json',result);return result

if __name__=='__main__':prepare()
