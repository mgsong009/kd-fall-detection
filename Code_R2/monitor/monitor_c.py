"""C loopback progress screen, reusing the A/B monitor without editing its files."""
import argparse
from http.server import ThreadingHTTPServer
from pathlib import Path
import monitor_b

ROOT = Path(__file__).resolve().parents[1] / 'results/experiment_c'
HTML = monitor_b.HTML.replace('실험 B', '실험 C').replace(
    '5초마다 자동 갱신 · Code_R2 · CPU 순차 학습',
    '5초마다 자동 갱신 · SisFall 선생 → KFall 학생 · 1·2·4·8명·전체 · CPU 순차 학습')


def serve(port=8768):
    # These bindings live only in the C server process; A/B files and servers are unchanged.
    monitor_b.ROOT, monitor_b.HTML = ROOT, HTML
    print(f'Experiment C monitor: http://127.0.0.1:{port}', flush=True)
    ThreadingHTTPServer(('127.0.0.1', port), monitor_b.Handler).serve_forever()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8768)
    serve(parser.parse_args().port)
