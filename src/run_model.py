"""Run one approved model and its full-partition evaluation."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    repo = Path(__file__).resolve().parents[1]
    configurations = json.loads((repo / 'configs/model_hyperparameters.json').read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=list(configurations), required=True)
    parser.add_argument('--work-dir', type=Path, default=Path('runs'))
    args = parser.parse_args()
    work = args.work_dir.resolve()
    full = work / 'full_classification_run'
    extension = work / 'extension_15_models'
    if not (full / 'data/complete.json').exists():
        raise FileNotFoundError('Run data_preparation.py before training')
    env = os.environ.copy()
    env['CICIOT_FULL_ROOT'] = str(full)
    env['CICIOT_EXTENSION_ROOT'] = str(extension)
    name = args.model
    if name in ['Linear_SVM_hinge', 'KNN', 'Bagging', 'LSTM', 'Bi_LSTM']:
        script = 'extension_run.py'
    elif name in ['MLP', '1D-CNN']:
        script = 'full_neural.py'
    elif name in ['Gaussian_Naive_Bayes', 'Ridge_Classifier', 'SGD_Classifier']:
        script = 'additional_models.py'
    elif name == 'Random_Forest':
        script = 'rf_disk_run.py'
        folder = full / 'results/Random_Forest'
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / 'configuration.json'
        if not path.exists():
            path.write_text(json.dumps(configurations[name]['saved_configuration'], indent=2))
    elif name == 'XGBoost':
        script = 'full_xgboost.py'
    else:
        script = 'full_classical.py'
    result_root = extension if script == 'extension_run.py' else full
    result_path = result_root / 'results' / name / 'result.json'
    if result_path.exists() and json.loads(result_path.read_text()).get('status') == 'completed':
        print('Completed result exists. Use a new work directory for a new run.')
        return
    subprocess.run([sys.executable, str(repo / 'src' / script), name], env=env, check=True)


if __name__ == '__main__':
    main()
