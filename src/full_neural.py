from full_common import *
import torch,copy,traceback
from models import MLP,CNN
torch.set_num_threads(2);torch.manual_seed(42);torch.use_deterministic_algorithms(True)
name=sys.argv[1];dest=ROOT/'results'/name;dest.mkdir(exist_ok=True)
model=(MLP() if name=='MLP' else CNN())
device='cuda' if torch.cuda.is_available() else ('xpu' if hasattr(torch,'xpu') and torch.xpu.is_available() else 'cpu');model.to(device)
save(dest/'configuration.json',{'stage':'full','model':name,'architecture':str(model),'device':device,'seed':42,'maximum_epochs':30,'patience':5,'batch_size':2048,'learning_rate':.001,'training_records':SIZES['training'],'validation_records':SIZES['validation'],'training_curve':'online minibatch accuracy/loss; final reported training metrics use the restored checkpoint'})
try:
    start=time.perf_counter();optimizer=torch.optim.Adam(model.parameters(),lr=.001);lossfn=torch.nn.CrossEntropyLoss();rng=np.random.default_rng(42);best=float('inf');wait=0;history=[];best_epoch=0
    X=array('training',scaled=True);Y=array('training','y');blocks=np.arange(0,len(Y),65536)
    for epoch in range(1,31):
        model.train();total_loss=0.;correct=0;seen=0
        for a in rng.permutation(blocks):
            xx=np.array(X[a:a+65536]);yy=np.array(Y[a:a+65536],dtype=np.int64);order=rng.permutation(len(yy))
            for j in range(0,len(yy),2048):
                ix=order[j:j+2048];xb=torch.from_numpy(xx[ix]).to(device);yb=torch.from_numpy(yy[ix]).to(device);optimizer.zero_grad();logits=model(xb);loss=lossfn(logits,yb)
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss; no rows dropped')
                loss.backward();optimizer.step();total_loss+=loss.item()*len(ix);correct+=(logits.argmax(1)==yb).sum().item();seen+=len(ix)
            if seen//2000000!=(seen-len(yy))//2000000:log(f'{name} epoch {epoch}: trained {seen:,}/{len(Y):,}')
        assert seen==SIZES['training'];model.eval();vl=0.;vc=0;vn=0
        with torch.no_grad():
            for _,vx,vy in batches('validation',scaled=True,size=2048):
                xb=torch.tensor(np.array(vx),device=device);yb=torch.tensor(np.array(vy,dtype=np.int64),device=device);z=model(xb);vl+=lossfn(z,yb).item()*len(vy);vc+=(z.argmax(1)==yb).sum().item();vn+=len(vy)
        assert vn==SIZES['validation'];vl/=vn;history.append({'epoch':epoch,'training_loss':total_loss/seen,'training_accuracy':correct/seen,'validation_loss':vl,'validation_accuracy':vc/vn});save(dest/'learning_curve.json',history);log(f'{name} epoch {epoch}: validation accuracy {vc/vn:.6f}, loss {vl:.6f}')
        if vl<best-1e-5:
            best=vl;wait=0;best_epoch=epoch;torch.save({'state_dict':model.state_dict(),'epoch':epoch,'model':name},ROOT/'models'/f'{name}.pt')
        else:wait+=1
        if wait>=5:break
    model.load_state_dict(torch.load(ROOT/'models'/f'{name}.pt',map_location=device,weights_only=True)['state_dict']);model.eval();fit_seconds=time.perf_counter()-start
    def predict(values):
        out=[]
        with torch.no_grad():
            for a in range(0,len(values),2048):out.append(torch.softmax(model(torch.tensor(np.array(values[a:a+2048]),device=device)),1).cpu().numpy())
        return np.concatenate(out)
    result=evaluate(name,predict,scaled=True);save(dest/'result.json',{'status':'completed','stage':'full','fit_seconds':fit_seconds,'best_epoch':best_epoch,'epochs_run':len(history),'metrics':result});log(name+' full-data evaluation complete')
except Exception:
    save(dest/'result.json',{'status':'failed','stage':'full','error':traceback.format_exc()});raise
