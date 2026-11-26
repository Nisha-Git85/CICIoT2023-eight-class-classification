from full_common import *
import xgboost as xgb
import traceback
name='XGBoost';dest=ROOT/'results'/name;dest.mkdir(exist_ok=True)
class Iterator(xgb.DataIter):
    def __init__(self,part):
        self.X=array(part);self.y=array(part,'y');self.pos=0
        super().__init__(cache_prefix=str(ROOT/'data'/('xgb_cache_'+part)),release_data=True)
    def reset(self):self.pos=0
    def next(self,input_data):
        if self.pos>=len(self.y):return False
        end=min(self.pos+262144,len(self.y));input_data(data=np.asarray(self.X[self.pos:end]),label=np.asarray(self.y[self.pos:end]));self.pos=end;return True
params={'objective':'multi:softprob','num_class':8,'tree_method':'hist','max_depth':6,'eta':.05,'max_bin':256,'nthread':2,'seed':42,'eval_metric':'mlogloss','device':'cpu'}
save(dest/'configuration.json',{'params':params,'maximum_rounds':300,'early_stopping_rounds':20,'training_rows':SIZES['training'],'validation_rows':SIZES['validation'],'test_rows':SIZES['test'],'stage':'full'})
try:
    start=time.perf_counter();log('Building full-training external-memory matrix')
    train=xgb.ExtMemQuantileDMatrix(Iterator('training'),max_bin=256)
    valid=xgb.ExtMemQuantileDMatrix(Iterator('validation'),max_bin=256,ref=train)
    history={};log('Starting full-data XGBoost training')
    model=xgb.train(params,train,num_boost_round=300,evals=[(valid,'validation')],early_stopping_rounds=20,evals_result=history,verbose_eval=5)
    seconds=time.perf_counter()-start;best=model.best_iteration+1;model=model[:best];model.save_model(ROOT/'models/XGBoost.ubj');save(dest/'history.json',history)
    del train,valid
    result=evaluate(name,lambda X:model.inplace_predict(X))
    save(dest/'result.json',{'status':'completed','stage':'full','fit_seconds_including_matrix_construction':seconds,'best_rounds':best,'metrics':result})
    log('Full XGBoost complete')
except Exception:
    save(dest/'result.json',{'status':'failed','stage':'full','error':traceback.format_exc()});raise
