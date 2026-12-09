"""Read-only browser monitor for the currently running Experiment F."""
import argparse
from http.server import ThreadingHTTPServer
from pathlib import Path

import monitor_b


ROOT = Path(__file__).resolve().parents[1] / 'results/experiment_f'
HTML = monitor_b.HTML.replace('실험 B', '실험 F').replace(
    '5초마다 자동 갱신 · Code_R2 · CPU 순차 학습',
    '5초마다 자동 갱신 · KFall LSTM/Transformer 6축·9채널 교사 → TinyCNN f8 · CPU 순차 학습')


def serve(port=8771):
    monitor_b.ROOT, monitor_b.HTML = ROOT, HTML
    print(f'Experiment F monitor: http://127.0.0.1:{port}', flush=True)
    ThreadingHTTPServer(('127.0.0.1', port), monitor_b.Handler).serve_forever()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8771)
    serve(parser.parse_args().port)
