"""Run or resume only CDIL-CNN using the frozen, smoke-tested implementation."""
import os
import sys
from pathlib import Path
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
os.environ['MPLCONFIGDIR'] = str(ROOT / 'logs' / 'matplotlib')
import json
import msvcrt
import traceback
import run_extension as experiment

def main():
    report = json.loads((ROOT / 'smoke_tests/report.json').read_text())
    verification = json.loads((ROOT / 'smoke_tests/verification.json').read_text())
    assert report['CDIL_CNN']['passed'] and verification['passed']
    assert verification['runner_sha256'] == experiment.digest(Path(experiment.__file__))
    with (ROOT / 'run.lock').open('a+b') as lock:
        lock.seek(0)
        lock.write(b'0')
        lock.flush()
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        experiment.guard(2.5)
        experiment.log('Starting CDIL-CNN only; CNN-BiLSTM-Attention remains paused')
        experiment.worker('CDIL_CNN')
        experiment.comparison()
        experiment.write(ROOT / 'cdil_cnn/completion.json', {'status': 'completed', 'model': 'CDIL_CNN'})

if __name__ == '__main__':
    try:
        main()
    except BaseException:
        experiment.write(ROOT / 'logs/cdil_last_error.json', {'error': traceback.format_exc()})
        raise
