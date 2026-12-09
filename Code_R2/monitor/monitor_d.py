"""D loopback progress screen, reusing the A/B monitor without editing its files."""
import argparse
from http.server import ThreadingHTTPServer
from pathlib import Path
import monitor_b

ROOT = Path(__file__).resolve().parents[1] / 'results/experiment_d'
HTML = monitor_b.HTML.replace('실험 B', '실험 D').replace(
    '5초마다 자동 갱신 · Code_R2 · CPU 순차 학습',
    '5초마다 자동 갱신 · 9채널 CNN4 교사 → 6축 f8·f4·f2·f1 학생 · CPU 순차 학습')


def serve(port=8769):
    # These bindings live only in the D server process; A/B/C files and servers are unchanged.
    monitor_b.ROOT, monitor_b.HTML = ROOT, HTML
    print(f'Experiment D monitor: http://127.0.0.1:{port}', flush=True)
    ThreadingHTTPServer(('127.0.0.1', port), monitor_b.Handler).serve_forever()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8769)
    serve(parser.parse_args().port)
