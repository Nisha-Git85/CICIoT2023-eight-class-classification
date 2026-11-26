"""Continue the original seeded forest with individually stored trees."""
from full_common import *
import joblib
import sklearn
from sklearn.ensemble import RandomForestClassifier

folder = ROOT / 'models/checkpoints/Random_Forest_trees'
folder.mkdir(exist_ok=True)
dest = ROOT / 'results/Random_Forest'
state_path = folder / 'progress.json'
maximum = np.iinfo(np.int32).max
params = json.loads((dest / 'configuration.json').read_text())['params']

def atomic_state(state):
    temp = state_path.with_suffix('.writing')
    save(temp, state)
    os.replace(temp, state_path)

def tree_file(i):
    return folder / f'tree_{i + 1:03}.joblib'

def store_tree(i, tree):
    path = tree_file(i)
    temp = path.with_suffix('.writing')
    with temp.open('wb') as f:
        joblib.dump(tree, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)

def run():
    X = array('training')
    y = array('training','y')
    identity = dict(features=FEATURES, classes=CLASSES, rows=SIZES,
        training_hashes={f:digest(ROOT/'data'/f) for f in ['training_X.npy','training_y.npy','training_row_id.npy']},
        manifest_sha256=digest(BENCH/'outputs/train_validation_manifest.parquet'),
        source_hashes=json.loads((ROOT/'data/source_hashes.json').read_text()))
    target = params['n_estimators']
    contract = dict(identity=identity, parameters={k:v for k,v in params.items() if k not in ('n_estimators','warm_start','verbose')},
                    target_trees=target, sklearn_version=sklearn.__version__, shape=list(X.shape), label_shape=list(y.shape))
    rng = np.random.RandomState(params['random_state'])
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if state['contract'] != contract:
            raise ValueError('Disk forest identity mismatch')
    else:
        state = dict(contract=contract, completed=0, fit_seconds=0.)
        atomic_state(state)
    start = state['completed']
    assert all(tree_file(i).is_file() for i in range(start))
    rng.randint(maximum,size=start)
    log(f'Resumed {start}/{target} trees')
    for i in range(start,target):
        model = RandomForestClassifier(**{**params,'n_estimators':1,'random_state':rng,'verbose':0})
        begin = time.perf_counter()
        model.fit(X,y)
        state['fit_seconds'] += time.perf_counter()-begin
        store_tree(i,model.estimators_[0])
        del model
        state['completed'] = i+1
        atomic_state(state)
        log(f'Saved {i+1}/{target} trees')

    # Sum in the original tree order and float64 precision, one partition at a time.
    times = {}
    for part,n in SIZES.items():
        scores = np.lib.format.open_memmap(folder/f'{part}_mean.npy',mode='w+',dtype='float64',shape=(n,len(CLASSES)))
        scores[:] = 0
        features = array(part)
        begin = time.perf_counter()
        for i in range(target):
            tree = joblib.load(tree_file(i),mmap_mode='r')
            for a in range(0,n,65536):
                batch = features[a:a+65536]
                scores[a:a+len(batch)] += tree.predict_proba(batch)
            del tree
        scores /= target
        scores.flush()
        times[part] = time.perf_counter()-begin
        del scores
    def score_batches():
        for part,n in SIZES.items():
            scores = np.load(folder/f'{part}_mean.npy',mmap_mode='r')
            for a in range(0,n,65536):
                yield scores[a:a+65536]
    iterator = score_batches()
    metrics = evaluate('Random_Forest',lambda x:next(iterator))
    for part in SIZES:
        metrics[part]['prediction_seconds'] = times[part]
    save(dest/'evaluation.json', metrics)
    save(dest/'result.json',dict(status='completed',stage='full',fit_seconds=state['fit_seconds'],metrics=metrics))

if __name__ == '__main__':
    run()
