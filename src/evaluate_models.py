"""Build the 16-model comparison from saved metrics; never train or predict."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-csv', type=Path, default=ROOT/'results/model_comparison.csv')
    parser.add_argument('--cdil-result', type=Path, default=ROOT/'results/cdil_cnn/result.json')
    parser.add_argument('--output', type=Path, default=ROOT/'results/comparison_16_models.csv')
    args = parser.parse_args()
    if args.output.resolve() in (args.base_csv.resolve(), args.cdil_result.resolve()):
        raise ValueError('Output must not overwrite either source')
    with args.base_csv.open(newline='', encoding='utf-8-sig') as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        rows = list(reader)
    if len(rows) != 15 or len({r['model'] for r in rows}) != 15:
        raise ValueError('Expected 15 distinct original models')
    if any(r['status'] != 'completed' for r in rows):
        raise ValueError('Original comparison contains incomplete results')
    result = json.loads(args.cdil_result.read_text())
    if result['status'] != 'completed' or result['model'] != 'CDIL_CNN':
        raise ValueError('Expected completed CDIL-CNN results')
    metrics = result['metrics']
    for part, count in [('training',21646064),('validation',5411516),('test',6764395)]:
        if metrics[part]['records'] != count:
            raise ValueError('Evaluation partition size mismatch: '+part)
    test = metrics['test']
    row = dict(model='CDIL_CNN', stage='full', status='completed',
               training_accuracy=metrics['training']['accuracy'],
               validation_accuracy=metrics['validation']['accuracy'],
               test_accuracy=test['accuracy'], fit_seconds=result['fit_seconds'],
               test_prediction_seconds=test['prediction_seconds'], scope='full training partition')
    row.update({k:test[k] for k in ['macro_precision','macro_recall','macro_f1','weighted_f1','kappa','auc_macro_ovr']})
    if set(row) != set(fields) or row['model'] in {r['model'] for r in rows}:
        raise ValueError('Schema mismatch or duplicate model')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows+[row])
    with args.output.open(newline='') as handle:
        saved = list(csv.DictReader(handle))
    assert len(saved) == 16 and saved[:15] == rows
    print(f'Saved and verified 16 models: {args.output}')

if __name__ == '__main__':
    main()
