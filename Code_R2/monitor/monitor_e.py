"""E loopback progress screen, reusing the existing B/C/D monitor."""

import argparse
from http.server import ThreadingHTTPServer
from pathlib import Path

import monitor_b


ROOT = Path(__file__).resolve().parents[1] / 'results/experiment_e'
HTML = monitor_b.HTML.replace('실험 B', '실험 E').replace(
    '5초마다 자동 갱신 · Code_R2 · CPU 순차 학습',
    '5초마다 자동 갱신 · SisFall 6/9채널 교사 → KFall 6축 f8·f4·f2 학생 · CPU 순차 학습')


def serve(port=8770):
    monitor_b.ROOT, monitor_b.HTML = ROOT, HTML
    print(f'Experiment E monitor: http://127.0.0.1:{port}', flush=True)
    ThreadingHTTPServer(('127.0.0.1', port), monitor_b.Handler).serve_forever()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8770)
    serve(parser.parse_args().port)
