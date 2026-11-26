from pathlib import Path
import os, sys, json, time, hashlib, csv, ctypes, random, traceback, argparse, ast, copy
os.environ['OMP_NUM_THREADS']='2'
os.environ['MKL_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='2'
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
BENCH=ROOT.parent
OLD=BENCH/'full_classification_run'
sys.path.insert(0,str(BENCH/'dependencies'))
import numpy as np
import torch
from torch import nn
from torch.nn.utils import weight_norm
META=json.loads((OLD/'data/complete.json').read_text())
CLASSES=META['classes']
SIZES={'training':21646064,'validation':5411516,'test':6764395}
NAMES=['CNN_BiLSTM_Attention','CDIL_CNN']
FOLDERS=dict(zip(NAMES,['cnn_bilstm_attention','cdil_cnn']))
CONFIG=dict(seed=42,batch_size=512,block_size=65536,maximum_epochs=15,patience=3,min_delta=1e-5,optimizer='Adam',learning_rate=.001,weight_decay=0.,loss='CrossEntropyLoss',selection='minimum full-validation loss',threads=2,device='cpu',balancing=None)
# Copy only the pure metric function, never import the original side-effectful runner.
source=OLD/'src/full_common.py'
tree=ast.parse(source.read_text())
metric_source=ast.get_source_segment(source.read_text(),next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='metrics_from_cm'))
exec(compile(metric_source,str(source),'exec'))

def write(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.writing');tmp.write_text(json.dumps(obj,indent=2,default=str));os.replace(tmp,path)

def atomic_torch(path,obj):
    tmp=path.with_suffix('.writing');torch.save(obj,tmp);os.replace(tmp,path)

def log(message):
    print(time.strftime('%Y-%m-%d %H:%M:%S'),message,flush=True)

def available():
    a=(ctypes.c_ulonglong*8)();a[0]=64;ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(a));return a[2]/2**30

def guard(minimum=1.5):
    if available()<minimum:raise MemoryError(f'Available RAM {available():.2f} GiB below {minimum} GiB safety floor; resume later without changing scope')

def data(part,kind='scaled'):
    return np.load(OLD/'data'/f'{part}_{kind}.npy',mmap_mode='r')

def seed():
    random.seed(42);np.random.seed(42);torch.manual_seed(42)
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)

def digest(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

class CNNBiLSTMAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding=nn.Linear(1,32)
        self.convs=nn.ModuleList([nn.Conv1d(32,32,k,padding=k//2) for k in (2,3,4)])
        self.lstm=nn.LSTM(32,32,num_layers=2,bidirectional=True,dropout=.5,batch_first=True)
        self.dropout=nn.Dropout(.5)
        self.fc1=nn.Linear(160,80);self.fc2=nn.Linear(80,8)
    def forward(self,x):
        z=self.dropout(self.embedding(x.unsqueeze(-1)))
        cnn=self.dropout(torch.cat([torch.tanh(c(z.transpose(1,2)).amax(dim=2)) for c in self.convs],dim=1))
        seq,(h,_)=self.lstm(z)
        query=torch.cat((h[-1],h[-2]),dim=1)
        weights=torch.softmax(torch.bmm(seq,query.unsqueeze(2)).squeeze(2),dim=1)
        attention=torch.bmm(seq.transpose(1,2),weights.unsqueeze(2)).squeeze(2)
        combined=self.dropout(torch.cat((cnn,attention),dim=1))
        return self.fc2(torch.tanh(self.fc1(torch.tanh(combined))))

class CDILBlock(nn.Module):
    def __init__(self,cin,cout,dilation):
        super().__init__()
        self.conv=weight_norm(nn.Conv1d(cin,cout,3,padding=dilation,dilation=dilation,padding_mode='circular'))
        self.conv.weight.data.normal_(0,.01);self.conv.bias.data.normal_(0,.01)
        self.res=nn.Conv1d(cin,cout,1) if cin!=cout else None
        if self.res is not None:
            self.res.weight.data.normal_(0,.01);self.res.bias.data.normal_(0,.01)
    def forward(self,x):
        return torch.relu(self.conv(x))+(x if self.res is None else self.res(x))

class CDILCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv=nn.Sequential(CDILBlock(1,20,1),CDILBlock(20,20,2),CDILBlock(20,20,4))
        self.classifier=nn.Linear(20,8)
    def forward(self,x):return self.classifier(self.conv(x.unsqueeze(1)).mean(dim=2))

def model_for(name):return CNNBiLSTMAttention() if name==NAMES[0] else CDILCNN()

def contract(name):
    paths=[OLD/'data'/f'{p}_{k}.npy' for p in SIZES for k in ('scaled','y','row_id')]
    return dict(model=name,config=CONFIG,classes=CLASSES,features=META['features'],sizes=SIZES,runner_sha256=digest(Path(__file__)),metric_sha256=hashlib.sha256(metric_source.encode()).hexdigest(),inputs=[(p.name,p.stat().st_size,p.stat().st_mtime_ns) for p in paths],scaler_sha256=digest(OLD/'models/scaler.joblib'))

def tensors(x,y=None):
    tx=torch.from_numpy(np.array(x,dtype=np.float32))
    return tx if y is None else (tx,torch.from_numpy(np.array(y,dtype=np.int64)))

def validation(model):
    model.eval();loss=0.;correct=0;n=0
    X,Y=data('validation'),data('validation','y')
    with torch.no_grad():
        for a in range(0,len(Y),CONFIG['batch_size']):
            if a%65536==0:guard()
            x,y=tensors(X[a:a+512],Y[a:a+512]);z=model(x)
            loss+=nn.functional.cross_entropy(z,y,reduction='sum').item();correct+=(z.argmax(1)==y).sum().item();n+=len(y)
    assert n==SIZES['validation']
    return loss/n,correct/n

def train(name,folder):
    guard(2.5);seed();model=model_for(name);optimizer=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=0.)
    cp=ROOT/'checkpoints'/f'{name}_latest.pt';bestpath=ROOT/'checkpoints'/f'{name}_best.pt';ct=contract(name)
    state=dict(contract=ct,epoch=0,offset=0,best=float('inf'),best_epoch=0,wait=0,history=[],elapsed=0.,loss_sum=0.,correct=0,seen=0,finished=False)
    if cp.exists():
        state=torch.load(cp,map_location='cpu',weights_only=False)
        assert state['contract']==ct,'Checkpoint configuration/input identity mismatch'
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);torch.set_rng_state(state['torch_rng']);random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng'])
        log(f"Resuming {name}: epoch {state['epoch']+1}, block {state['offset']}")
    start=time.perf_counter();prior=state['elapsed']
    def persist():
        state.update(model=model.state_dict(),optimizer=optimizer.state_dict(),torch_rng=torch.get_rng_state(),python_rng=random.getstate(),numpy_rng=np.random.get_state(),elapsed=prior+time.perf_counter()-start)
        atomic_torch(cp,state)
        write(folder/'progress.json',{k:state[k] for k in ('epoch','offset','best','best_epoch','wait','elapsed','seen','finished')})
    X,Y=data('training'),data('training','y')
    write(folder/'configuration.json',dict(**CONFIG,architecture=str(model),parameter_count=sum(p.numel() for p in model.parameters()),input_shape=[None,39],classes=CLASSES,features=META['features'],sizes=SIZES,preprocessing=META['preprocessing'],contract=ct,torch_version=torch.__version__,numpy_version=np.__version__))
    while state['epoch']<15 and not state['finished']:
        epoch=state['epoch'];blocks=np.random.default_rng(42+epoch).permutation(np.arange(0,len(Y),65536));model.train()
        for block in range(state['offset'],len(blocks)):
            guard();a=int(blocks[block]);xx=np.array(X[a:a+65536]);yy=np.array(Y[a:a+65536],dtype=np.int64)
            order=np.random.default_rng(np.random.SeedSequence([42,epoch,a])).permutation(len(yy))
            for j in range(0,len(yy),512):
                ix=order[j:j+512];x,y=tensors(xx[ix],yy[ix]);optimizer.zero_grad(set_to_none=True);z=model(x);loss=nn.functional.cross_entropy(z,y)
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss; no records discarded')
                loss.backward();optimizer.step();state['loss_sum']+=loss.item()*len(y);state['correct']+=(z.argmax(1)==y).sum().item();state['seen']+=len(y)
            state['offset']=block+1;persist()
            if block%16==0:log(f"{name} epoch {epoch+1}: {state['seen']:,}/{len(Y):,}; elapsed {state['elapsed']/3600:.2f} h")
        assert state['seen']==len(Y)
        vl,va=validation(model)
        state['history'].append(dict(epoch=epoch+1,training_loss=state['loss_sum']/len(Y),training_accuracy=state['correct']/len(Y),validation_loss=vl,validation_accuracy=va))
        if vl<state['best']-1e-5:
            state.update(best=vl,best_epoch=epoch+1,wait=0)
            atomic_torch(bestpath,dict(model=model.state_dict(),epoch=epoch+1,validation_loss=vl,contract=ct))
        else:state['wait']+=1
        state.update(epoch=epoch+1,offset=0,loss_sum=0.,correct=0,seen=0,finished=state['wait']>=3 or epoch+1>=15)
        persist();write(folder/'learning_curve.json',state['history']);log(f'{name} epoch {epoch+1}: validation loss={vl:.6f}, accuracy={va:.6f}')
    model.load_state_dict(torch.load(bestpath,map_location='cpu',weights_only=False)['model']);model.eval()
    return model,state

def evaluate(name,model,folder):
    from sklearn.metrics import roc_auc_score,roc_curve
    result={}
    for part,n in SIZES.items():
        done=folder/f'{part}_metrics.json'
        if done.exists():result[part]=json.loads(done.read_text());continue
        progress=folder/f'{part}_evaluation_progress.json';st=json.loads(progress.read_text()) if progress.exists() else dict(offset=0,cm=np.zeros((8,8),dtype=int).tolist(),seconds=0.)
        predpath=folder/f'{part}_predictions.npy';scorepath=folder/'test_scores.npy'
        preds=np.lib.format.open_memmap(predpath,mode='r+' if progress.exists() else 'w+',dtype='uint8',shape=(n,))
        scores=np.lib.format.open_memmap(scorepath,mode='r+' if progress.exists() else 'w+',dtype='float32',shape=(n,8)) if part=='test' else None
        X,Y=data(part),data(part,'y');cm=np.array(st['cm'],dtype=np.int64)
        with torch.no_grad():
            for a in range(st['offset'],n,65536):
                guard();end=min(a+65536,n);t=time.perf_counter();out=[]
                for b in range(a,end,512):out.append(model(tensors(X[b:min(b+512,end)])).softmax(1).numpy())
                p=np.concatenate(out);st['seconds']+=time.perf_counter()-t
                assert p.shape==(end-a,8) and np.isfinite(p).all() and np.allclose(p.sum(1),1,atol=1e-5)
                pr=p.argmax(1);preds[a:end]=pr;cm+=np.bincount(np.array(Y[a:end],dtype=np.int64)*8+pr,minlength=64).reshape(8,8)
                if scores is not None:scores[a:end]=p;scores.flush()
                preds.flush();st.update(offset=end,cm=cm.tolist());write(progress,st)
                if a%1048576==0:log(f'{name} evaluating {part}: {end:,}/{n:,}')
        assert cm.sum()==n
        m=metrics_from_cm(cm);m['prediction_seconds']=st['seconds'];write(done,m);result[part]=m
        del preds,scores
    scores=np.load(folder/'test_scores.npy',mmap_mode='r');y=data('test','y');curves={};aucs=[]
    for k,cl in enumerate(CLASSES):
        guard(2.5);aucpath=folder/f'auc_{k}.json';curvepath=folder/f'roc_{k}.npz'
        if aucpath.exists() and curvepath.exists():
            aucs.append(json.loads(aucpath.read_text())['auc']);loaded=np.load(curvepath);curves[f'fpr_{k}']=loaded['fpr'];curves[f'tpr_{k}']=loaded['tpr'];continue
        binary=y==k;auc=float(roc_auc_score(binary,scores[:,k]));fpr,tpr,_=roc_curve(binary,scores[:,k]);ix=np.unique(np.linspace(0,len(fpr)-1,min(3000,len(fpr)),dtype=int));fpr,tpr=fpr[ix],tpr[ix]
        aucs.append(auc);curves[f'fpr_{k}']=fpr;curves[f'tpr_{k}']=tpr;np.savez_compressed(curvepath,fpr=fpr,tpr=tpr);write(aucpath,dict(auc=auc));log(f'{name} AUC {cl}: {auc:.6f}')
    result['test'].update(auc_macro_ovr=float(np.mean(aucs)),auc_by_class=dict(zip(CLASSES,aucs)),auc_weighted_ovr=float(np.average(aucs,weights=np.bincount(y,minlength=8))))
    np.savez_compressed(folder/'roc_plot_points.npz',**curves);write(folder/'evaluation.json',result)
    return result

def figures(name,folder,metrics,history):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    def save(fig,suffix):
        for ext in ('png','pdf'):fig.savefig(ROOT/'figures'/f'{name}_{suffix}.{ext}',bbox_inches='tight',dpi=160)
        plt.close(fig)
    cm=np.array(metrics['test']['confusion_matrix'])
    for norm in (False,True):
        values=cm/cm.sum(1,keepdims=True) if norm else cm;fig,ax=plt.subplots(figsize=(10,8));im=ax.imshow(values,cmap='Blues');fig.colorbar(im,ax=ax);ax.set(xticks=range(8),yticks=range(8),xticklabels=CLASSES,yticklabels=CLASSES,xlabel='Predicted',ylabel='True',title=name);plt.setp(ax.get_xticklabels(),rotation=45,ha='right')
        for i in range(8):
            for j in range(8):ax.text(j,i,f'{values[i,j]:.2f}' if norm else str(values[i,j]),ha='center',va='center',fontsize=7,color='white' if values[i,j]>values.max()/2 else 'black')
        save(fig,'confusion_normalized' if norm else 'confusion_counts')
    curves=np.load(folder/'roc_plot_points.npz');fig,ax=plt.subplots()
    for k,cl in enumerate(CLASSES):ax.plot(curves[f'fpr_{k}'],curves[f'tpr_{k}'],label=f"{cl}: {metrics['test']['auc_by_class'][cl]:.4f}")
    ax.set(xlabel='False positive rate',ylabel='True positive rate',title=name);ax.legend(fontsize=7);save(fig,'roc')
    for metric in ('loss','accuracy'):
        fig,ax=plt.subplots()
        for p in ('training','validation'):ax.plot([h['epoch'] for h in history],[h[f'{p}_{metric}'] for h in history],label=p)
        ax.set(xlabel='Epoch',ylabel=metric,title=name);ax.legend();save(fig,metric)
    fig,ax=plt.subplots(figsize=(6,6));values=np.array([[metrics['test']['per_class'][cl][m] for m in ('precision','recall','f1')] for cl in CLASSES]);im=ax.imshow(values,vmin=0,vmax=1,cmap='Blues');fig.colorbar(im,ax=ax);ax.set(yticks=range(8),yticklabels=CLASSES,xticks=range(3),xticklabels=['Precision','Recall','F1'],title=name);save(fig,'per_class')

def comparison():
    old=BENCH/'extension_15_models/comparison_15.csv'
    with old.open(newline='') as f:reader=csv.DictReader(f);fields=reader.fieldnames;rows=list(reader)
    assert len(rows)==15
    baseline=json.loads((ROOT/'provenance.json').read_text())
    assert digest(old)==baseline['comparison_15_sha256'],'Original comparison changed; investigate before merging'
    for name in NAMES:
        p=ROOT/FOLDERS[name]/'result.json'
        if not p.exists():return
        r=json.loads(p.read_text());m=r['metrics'];t=m['test']
        row=dict(model=name,stage='full',status='completed',training_accuracy=m['training']['accuracy'],validation_accuracy=m['validation']['accuracy'],test_accuracy=t['accuracy'],fit_seconds=r['fit_seconds'],test_prediction_seconds=t['prediction_seconds'],scope='full training partition')
        row.update({k:t[k] for k in ('macro_precision','macro_recall','macro_f1','weighted_f1','kappa','auc_macro_ovr')});rows.append(row)
    out=ROOT/'comparison_17_models.csv';tmp=out.with_suffix('.writing')
    with tmp.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    os.replace(tmp,out)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for metric in ('test_accuracy','macro_f1'):
        fig,ax=plt.subplots(figsize=(10,7));ax.barh([r['model'] for r in rows],[float(r[metric]) for r in rows]);ax.set(xlabel=metric,xlim=(0,1));fig.tight_layout()
        for ext in ('png','pdf'):fig.savefig(ROOT/'figures'/f'comparison_17_{metric}.{ext}',dpi=160)
        plt.close(fig)

def smoke():
    seed();guard(2.5);report={};folder=ROOT/'smoke_tests';folder.mkdir(exist_ok=True)
    for part,n in SIZES.items():
        x,y=data(part),data(part,'y');assert x.shape==(n,39) and x.dtype==np.float32 and y.shape==(n,)
    # Smoke training uses training records only; no held-out examples are evaluated.
    x,y=tensors(data('training')[:32],data('training','y')[:32])
    for name in NAMES:
        seed();m=model_for(name);o=torch.optim.Adam(m.parameters(),lr=.001);t=time.perf_counter()
        def step(model,opt):
            opt.zero_grad();z=model(x);assert z.shape==(32,8);loss=nn.functional.cross_entropy(z,y);assert torch.isfinite(loss);loss.backward();opt.step();return float(loss.detach())
        loss=step(m,o);cp=folder/f'{name}.pt';atomic_torch(cp,dict(model=m.state_dict(),optimizer=o.state_dict(),rng=torch.get_rng_state()))
        step(m,o);expected=copy.deepcopy(m.state_dict());saved=torch.load(cp,weights_only=False);restored=model_for(name);opt=torch.optim.Adam(restored.parameters(),lr=.001);restored.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);torch.set_rng_state(saved['rng']);step(restored,opt)
        assert all(torch.equal(v,restored.state_dict()[k]) for k,v in expected.items()),'Resume did not reproduce next optimization step'
        restored.eval()
        with torch.no_grad():p=restored(x).softmax(1).numpy()
        assert np.allclose(p.sum(1),1,atol=1e-5)
        cm=np.eye(8,dtype=np.int64);mtr=metrics_from_cm(cm);assert mtr['accuracy']==1. and mtr['macro_f1']==1.
        # Benchmark representative full-sized batches, never fit a substitute experiment.
        xb,yb=tensors(data('training')[:512],data('training','y')[:512]);restored.train();start=time.perf_counter()
        for _ in range(3):opt.zero_grad();nn.functional.cross_entropy(restored(xb),yb).backward();opt.step()
        seconds=(time.perf_counter()-start)/3
        report[name]=dict(passed=True,initial_loss=loss,parameters=sum(p.numel() for p in restored.parameters()),batch_512_training_seconds=seconds,estimated_training_only_epoch_hours=seconds*np.ceil(SIZES['training']/512)/3600,elapsed_seconds=time.perf_counter()-t,resume_next_step_bitwise_equal=True)
        log(f'Smoke passed {name}: {report[name]}')
    synthetic=metrics_from_cm(np.eye(8,dtype=np.int64));synthetic['auc_by_class']=dict.fromkeys(CLASSES,1.)
    np.savez_compressed(folder/'roc_plot_points.npz',**{f'{v}_{k}':np.array([0.,1.]) for k in range(8) for v in ('fpr','tpr')})
    figures('SMOKE_SYNTHETIC',folder,{'test':synthetic},[dict(epoch=1,training_loss=1.,validation_loss=1.,training_accuracy=.5,validation_accuracy=.5)])
    write(ROOT/'smoke_tests/report.json',report)

def worker(name):
    folder=ROOT/FOLDERS[name];folder.mkdir(exist_ok=True)
    if (folder/'result.json').exists():log(name+' already complete');return
    model,state=train(name,folder);t=time.perf_counter();metrics=evaluate(name,model,folder)
    figures(name,folder,metrics,state['history'])
    write(folder/'result.json',dict(model=name,status='completed',stage='full',fit_seconds=state['elapsed'],evaluation_wall_seconds_this_session=time.perf_counter()-t,best_epoch=state['best_epoch'],epochs_run=state['epoch'],metrics=metrics))
    log(name+' complete')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['smoke','run']);args=parser.parse_args()
    if args.action=='smoke':smoke();return
    report=json.loads((ROOT/'smoke_tests/report.json').read_text())
    assert all(report[n]['passed'] for n in NAMES),'Passing smoke tests required'
    assert json.loads((ROOT/'smoke_tests/verification.json').read_text())['runner_sha256']==digest(Path(__file__)),'Smoke verification does not match runner'
    import msvcrt
    lock=(ROOT/'run.lock').open('a+b');lock.seek(0);lock.write(b'0');lock.flush();lock.seek(0)
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    for name in NAMES:
        guard(2.5);worker(name)
    comparison();write(ROOT/'completion.json',dict(status='completed',models=NAMES));log('Both full-data models and 17-model comparison complete')

if __name__=='__main__':
    try:main()
    except BaseException:
        write(ROOT/'logs/last_error.json',dict(error=traceback.format_exc(),time=time.strftime('%Y-%m-%d %H:%M:%S')));raise

