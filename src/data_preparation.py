"""Prepare memory-mapped arrays using the recorded stratified split algorithm."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-dir', type=Path, required=True)
    parser.add_argument('--work-dir', type=Path, default=Path('runs'))
    parser.add_argument('--manifest', type=Path, help='Existing original membership manifest')
    args = parser.parse_args()
    import duckdb
    repo = Path(__file__).resolve().parents[1]
    work = args.work_dir.resolve()
    outputs = work / 'outputs'
    outputs.mkdir(parents=True, exist_ok=True)
    hashes = json.loads((repo / 'configs/source_hashes.json').read_text())
    identities = {}
    for name in ['train', 'test']:
        path = (args.dataset_dir / f'{name}.parquet').resolve()
        with path.open('rb') as handle:
            checksum = hashlib.file_digest(handle, 'sha256').hexdigest()
        if checksum != hashes[name]['sha256']:
            raise ValueError(f'{name} differs from the cleaned dataset used in this experiment')
        identities[name] = {'path': str(path), 'sha256': checksum}
    manifest = outputs / 'train_validation_manifest.parquet'
    if manifest.exists():
        raise FileExistsError('Use a new work directory to avoid overwriting an existing preparation')
    if args.manifest:
        shutil.copyfile(args.manifest, manifest)
    else:
        if duckdb.__version__ != '2.0.0':
            raise RuntimeError('Recreating the hash-ranked split requires recorded DuckDB 2.0.0')
        connection = duckdb.connect()
        connection.execute("SET memory_limit='768MB'")
        connection.execute('SET threads=2')
        escaped = str(identities['train']['path']).replace("'", "''")
        connection.execute(f"CREATE VIEW train_source AS SELECT * FROM read_parquet('{escaped}',file_row_number=true)")
        counts = connection.execute('SELECT Label,count(*) FROM train_source GROUP BY Label ORDER BY Label').fetchall()
        target = round(sum(n for _, n in counts) * .2)
        allocation = {label: n // 5 for label, n in counts}
        remaining = target - sum(allocation.values())
        for label, n in sorted(counts, key=lambda x: (-(x[1] % 5), x[0]))[:remaining]:
            allocation[label] += 1
        connection.execute('CREATE TABLE allocation(label VARCHAR,validation_n BIGINT)')
        connection.executemany('INSERT INTO allocation VALUES (?,?)', list(allocation.items()))
        connection.execute('''CREATE TABLE split AS SELECT file_row_number AS row_id, Label,
            CASE WHEN row_number() OVER (PARTITION BY Label ORDER BY hash(file_row_number,42),file_row_number)
            <=validation_n THEN 'validation' ELSE 'training' END AS partition
            FROM train_source JOIN allocation USING(Label)''')
        escaped_manifest = str(manifest).replace("'", "''")
        connection.execute(f"COPY (SELECT * FROM split ORDER BY row_id) TO '{escaped_manifest}' (FORMAT PARQUET)")
        connection.close()
    (outputs / 'source_identity.json').write_text(json.dumps(identities, indent=2))
    shutil.copyfile(repo / 'configs/data_protocol.json', outputs / 'audit_protocol.json')
    os.environ['CICIOT_FULL_ROOT'] = str(work / 'full_classification_run')
    from full_common import prepare
    prepare()


if __name__ == '__main__':
    main()
