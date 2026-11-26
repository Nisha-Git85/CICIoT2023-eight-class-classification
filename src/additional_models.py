from full_common import *
import joblib,copy,traceback
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import log_loss,roc_auc_score,confusion_matrix
class Gaussian:
    def predict_proba(self,X):
        from scipy.special import softmax
        X=np.asarray(X,dtype=float);scores=np.column_stack([np.log(self.prior[k])-.5*np.sum(np.log(2*np.pi*self.var[k])+(X-self.mean[k])**2/self.var[k],axis=1) for k in range(8)])
        return softmax(scores,axis=1)
class Ridge:
    def decision_function(self,X):return X@self.coef+self.intercept

def fit(name,iterator,n,validation):
    history=[]
    if name=='SGD_Classifier':
        model=SGDClassifier(loss='log_loss',penalty='l2',alpha=.0001,learning_rate='optimal',random_state=42,shuffle=True,average=True)
        best=float('inf');state=None;wait=0
        for epoch in range(1,21):
            count=0
            for _,X,y in iterator():model.partial_fit(X,y,classes=np.arange(8));count+=len(y)
            assert count==n
            loss=0;correct=0;vn=0
            for _,X,y in validation():
                p=model.predict_proba(X);loss+=log_loss(y,p,labels=range(8))*len(y);correct+=(p.argmax(1)==y).sum();vn+=len(y)
            loss/=vn;history.append({'epoch':epoch,'validation_loss':loss,'validation_accuracy':float(correct/vn)})
            log(f'{name} epoch {epoch}: validation loss {loss:.6f}')
            if loss<best-1e-5:best=loss;state=copy.deepcopy(model);wait=0
            else:wait+=1
            if wait>=3:break
        return state,history
    counts=np.zeros(8,dtype=np.int64);sums=np.zeros((8,39));sq=np.zeros((8,39));xtx=np.zeros((39,39))
    for _,X,y in iterator():
        X=np.asarray(X,dtype=np.float64)
        if name=='Ridge_Classifier':xtx+=X.T@X
        for k in range(8):
            a=X[y==k];counts[k]+=len(a);sums[k]+=a.sum(0)
            if name=='Gaussian_Naive_Bayes':sq[k]+=(a*a).sum(0)
    assert counts.sum()==n
    if name=='Gaussian_Naive_Bayes':
        model=Gaussian();model.mean=sums/counts[:,None];globalvar=sq.sum(0)/n-(sums.sum(0)/n)**2;epsilon=1e-9*globalvar.max();model.var=np.maximum(sq/counts[:,None]-model.mean**2,0)+epsilon;model.prior=counts/n;return model,history
    mean=sums.sum(0)/n;target_mean=2*counts/n-1;cross=2*sums.T-sums.sum(0)[:,None];cov=xtx-n*np.outer(mean,mean);rhs=cross-n*np.outer(mean,target_mean)
    candidates=[]
    for alpha in [.1,1.,10.]:
        model=Ridge();model.coef=np.linalg.solve(cov+alpha*np.eye(39),rhs);model.intercept=target_mean-mean@model.coef;model.alpha=alpha;cm=np.zeros((8,8),dtype=np.int64)
        for _,X,y in validation():cm+=np.bincount(y.astype(int)*8+model.decision_function(X).argmax(1),minlength=64).reshape(8,8)
        metric=metrics_from_cm(cm)['macro_f1'];history.append({'alpha':alpha,'validation_macro_f1':metric});candidates.append((metric,model))
    return max(candidates,key=lambda x:x[0])[1],history

if __name__=='__main__':
    name=sys.argv[1];dest=ROOT/'results'/name;dest.mkdir(exist_ok=True)
    config={'stage':'full','rows':SIZES,'scaling':'training-only StandardScaler','class_balancing':'none','seed':42,'model':name,'implementation':'Gaussian NB uses full-training class moments and var_smoothing=1e-9; Ridge uses exact sufficient statistics, OVR -1/+1 targets and unpenalized intercept; SGD uses averaged log-loss SGD, alpha=1e-4, at most 20 full-data passes, validation-loss patience=3.'}
    save(dest/'configuration.json',config)
    try:
        t=time.perf_counter();model,history=fit(name,lambda:batches('training',True),SIZES['training'],lambda:batches('validation',True));seconds=time.perf_counter()-t
        joblib.dump(model,ROOT/'models'/f'{name}.joblib');save(dest/'selection_history.json',history)
        result=evaluate(name,model.decision_function if name=='Ridge_Classifier' else model.predict_proba,scaled=True);save(dest/'result.json',{'status':'completed','stage':'full','fit_seconds':seconds,'metrics':result})
    except Exception:
        save(dest/'result.json',{'status':'failed','stage':'full','error':traceback.format_exc()});raise
