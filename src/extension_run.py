"""Sequential CICIoT extension; run from extension_15_models/src."""
from pathlib import Path
import os, sys, time, json, csv, subprocess, traceback, ctypes
EXT = Path(os.environ['CICIOT_EXTENSION_ROOT'])
OLD = EXT.parent / 'full_classification_run'
NAMES = ['Linear_SVM_hinge','Bagging','KNN','LSTM','Bi_LSTM']
for sub in ['logs','results','models','figures']:
    (EXT/sub).mkdir(exist_ok=True)
def write(path, obj):
    tmp = path.with_suffix('.writing')
    tmp.write_text(json.dumps(obj,indent=2,default=str))
    os.replace(tmp,path)
def free():
    info=(ctypes.c_ulonglong*8)()
    info[0]=64
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(info))
    return info[2]/2**30
def worker(name):
    import numpy as np, joblib
    os.environ['CICIOT_FULL_ROOT']=str(OLD)
    
    import full_common as c
    def data(part,what='X',scaled=False):
        key='scaled' if scaled and what=='X' else what
        return np.load(OLD/'data'/f'{part}_{key}.npy',mmap_mode='r')
    c.ROOT=EXT
    c.array=data
    d=EXT/'results'/name
    d.mkdir(exist_ok=True)
    modelpath=EXT/'models'/f'{name}.joblib'
    def checkpoint(model):
        tmp=modelpath.with_suffix('.writing')
        joblib.dump(model,tmp)
        os.replace(tmp,modelpath)
    scaled=name!='Bagging'
    X=data('training',scaled=scaled)
    y=data('training','y')
    for part,n in c.SIZES.items():
        assert data(part,scaled=scaled).shape==(n,39)
        assert np.array_equal(np.unique(data(part,'y')),np.arange(8))
    assert c.CLASSES==json.loads((OLD/'data/complete.json').read_text())['classes']
    rng=np.random.RandomState(42)
    resume_dir=d/'resume_v1'
    resume_dir.mkdir(exist_ok=True)
    statefile=resume_dir/'training.joblib'
    import hashlib
    contract=(name,c.CLASSES,c.FEATURES,c.SIZES,42,[(f.name,f.stat().st_size,f.stat().st_mtime_ns) for f in sorted((OLD/'data').glob('*.npy'))],hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    state=joblib.load(statefile) if statefile.exists() else {}
    if state and state['contract']!=contract: raise ValueError('Checkpoint input or runner mismatch')
    begin=time.perf_counter()-state.get('elapsed',0.)
    def persist(**values):
        values.update(contract=contract,elapsed=time.perf_counter()-begin)
        tmp=statefile.with_suffix('.writing')
        joblib.dump(values,tmp)
        os.replace(tmp,statefile)
    def epochs(limit,batch):
        for epoch in range(state.get('epoch',0),limit):
            order=np.random.RandomState(42)
            for _ in range(epoch+1): blocks=order.permutation(np.arange(0,len(y),batch))
            offset=state.get('offset',0) if epoch==state.get('epoch') else 0
            yield epoch,enumerate(blocks[offset:],offset)
    if name=='Linear_SVM_hinge':
        from sklearn.linear_model import SGDClassifier
        model=SGDClassifier(loss='hinge',alpha=.0001,penalty='l2',average=True,random_state=42)
        model=state.get('model',model)
        best=state.get('best',-1); best_epoch=state.get('best_epoch',-1)
        for epoch,blocks in epochs(20,8192):
            for block,a in blocks:
                model.partial_fit(X[a:a+8192],y[a:a+8192],classes=np.arange(8))
                if block%32==0: persist(model=model,epoch=epoch,offset=block+1,best=best,best_epoch=best_epoch)
            cm=np.zeros((8,8),dtype=np.int64)
            for _,xx,yy in c.batches('validation',True):
                cm+=np.bincount(8*yy+model.predict(xx),minlength=64).reshape(8,8)
            score=c.metrics_from_cm(cm)['macro_f1']
            print(epoch+1,score,flush=True)
            if score>best:
                best=score; best_epoch=epoch; checkpoint(model)
            finished=epoch-best_epoch>=3
            persist(model=model,epoch=20 if finished else epoch+1,offset=0,best=best,best_epoch=best_epoch)
            if finished: break
        predict=joblib.load(modelpath).decision_function
    elif name=='Bagging':
        from sklearn.tree import DecisionTreeClassifier
        trees=state.get('trees',[])
        if state: rng.set_state(state['rng'])
        elif modelpath.exists():
            trees=joblib.load(modelpath)
            for tree in trees:
                rng.randint(len(y),size=250000)
                assert tree.random_state==int(rng.randint(2**31-1))
            print('Imported earlier Bagging checkpoint:',len(trees),'trees; prior fit duration unavailable',flush=True)
            write(d/'timing_note.json',dict(note='Reported fit time excludes trees saved by the earlier runner.'))
        for i in range(len(trees),30):
            idx=rng.randint(len(y),size=250000)
            tree=DecisionTreeClassifier(max_depth=16,min_samples_leaf=5,random_state=int(rng.randint(2**31-1)))
            tree.fit(X[idx],y[idx])
            trees.append(tree)
            persist(trees=trees,rng=rng.get_state())
        checkpoint(trees)
        print('saved trees',len(trees),flush=True)
        def predict(xx):
            total=np.zeros((len(xx),8))
            for tree in trees: total[:,tree.classes_]+=tree.predict_proba(xx)
            return total/len(trees)
    elif name=='KNN':
        from sklearn.neighbors import KNeighborsClassifier
        counts=np.bincount(y,minlength=8)
        quota=counts*10000/len(y)
        allocation=quota.astype(int)
        allocation[np.argsort(-(quota-allocation))[:10000-allocation.sum()]]+=1
        idx=np.sort(np.concatenate([rng.choice(np.flatnonzero(y==k),size=v,replace=False) for k,v in enumerate(allocation)]))
        np.save(d/'reference_row_ids.npy',data('training','row_id')[idx])
        model=joblib.load(modelpath) if modelpath.exists() else KNeighborsClassifier(n_neighbors=5,algorithm='brute',weights='uniform',n_jobs=1).fit(X[idx],y[idx])
        checkpoint(model)
        fit=time.perf_counter()-begin
        def predict(xx):
            return np.concatenate([model.predict_proba(xx[a:a+256]) for a in range(0,len(xx),256)])
        sample=X[rng.choice(len(y),size=4096,replace=False)]
        predict(sample[:256])
        t=time.perf_counter(); predict(sample)
        rate=4096/(time.perf_counter()-t)
        estimates={p:n/rate/3600 for p,n in c.SIZES.items()}
        write(d/'benchmark.json',dict(rows_per_second=rate,hours=estimates,class_counts=allocation.tolist(),threshold_hours=24))
        if sum(estimates.values())>24: raise RuntimeError(f'KNN projected evaluation exceeds one day: {estimates}')
    else:
        import torch
        from torch import nn
        torch.manual_seed(42); torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
        bi=name=='Bi_LSTM'
        net=nn.LSTM(1,16,batch_first=True,bidirectional=bi)
        head=nn.Linear(32 if bi else 16,8)
        opt=torch.optim.Adam(list(net.parameters())+list(head.parameters()),lr=.001)
        def logits(xx):
            _,(h,_)=net(torch.from_numpy(np.array(xx,copy=True)).unsqueeze(-1))
            return head(torch.cat([h[-2],h[-1]],1) if bi else h[-1])
        best=state.get('best',float('inf')); best_epoch=state.get('best_epoch',-1)
        if state:
            net.load_state_dict(state['net']); head.load_state_dict(state['head']); opt.load_state_dict(state['opt'])
        def neural_save(epoch,offset):
            persist(net=net.state_dict(),head=head.state_dict(),opt=opt.state_dict(),epoch=epoch,offset=offset,best=best,best_epoch=best_epoch)
        for epoch,blocks in epochs(15,512):
            for block,a in blocks:
                opt.zero_grad()
                loss=nn.functional.cross_entropy(logits(X[a:a+512]),torch.tensor(y[a:a+512],dtype=torch.long))
                loss.backward(); opt.step()
                if block%128==0: neural_save(epoch,block+1)
            loss=0.
            with torch.no_grad():
                for _,xx,yy in c.batches('validation',True,512):
                    loss+=nn.functional.cross_entropy(logits(xx),torch.tensor(yy,dtype=torch.long),reduction='sum').item()
            print(epoch+1,loss/c.SIZES['validation'],flush=True)
            if loss<best:
                best=loss; best_epoch=epoch; checkpoint((net.state_dict(),head.state_dict()))
            finished=epoch-best_epoch>=3
            neural_save(15 if finished else epoch+1,0)
            if finished: break
        weights=joblib.load(modelpath); net.load_state_dict(weights[0]); head.load_state_dict(weights[1])
        @torch.no_grad()
        def predict(xx):
            return np.concatenate([logits(xx[a:a+512]).softmax(1).numpy() for a in range(0,len(xx),512)])
    if name!='KNN': fit=time.perf_counter()-begin
    timing=resume_dir/'fit.json'
    if timing.exists(): fit=json.loads(timing.read_text())['seconds']
    else: write(timing,dict(seconds=fit))
    # Cache scores and original prediction duration atomically in evaluator traversal order.
    position=0
    durations=[]
    def cached(xx):
        nonlocal position
        f=resume_dir/f'scores_{position:05}.joblib'
        position+=1
        if f.exists():
            scores,seconds=joblib.load(f)
        else:
            t=time.perf_counter()
            scores=predict(xx)
            seconds=time.perf_counter()-t
            tmp=f.with_suffix('.writing')
            joblib.dump((scores,seconds),tmp); os.replace(tmp,f)
        durations.append(seconds)
        return scores
    metrics=c.evaluate(name,cached,scaled)
    start=0
    for part,count in c.SIZES.items():
        end=start+(count+65535)//65536
        metrics[part]['prediction_seconds']=sum(durations[start:end])
        start=end
    write(d/'evaluation.json',metrics)
    for p,n in c.SIZES.items():
        pred=np.load(d/f'{p}_predictions.npy',mmap_mode='r')
        assert pred.shape==(n,) and np.all(pred<8)
        assert abs(np.mean(pred==data(p,'y'))-metrics[p]['accuracy'])<1e-12
    write(d/'result.json',dict(status='completed',metrics=metrics,fit_seconds=fit))
if __name__=='__main__':
    worker(sys.argv[1])
