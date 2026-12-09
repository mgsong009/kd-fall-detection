"""Read-only loopback monitor: serves aggregate progress, never raw predictions/data."""

import argparse
import ctypes
import json
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results/experiment_b"
HTML = """<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>실험 B 진행 상황</title><style>body{font:16px system-ui;background:#eef2f8;color:#17243a;margin:30px auto;max-width:1100px;padding:0 20px}section{background:white;border-radius:16px;padding:24px;margin:18px 0;box-shadow:0 4px 20px #17243a0b}h1{font-size:30px}h2{font-size:20px}progress{width:100%;height:28px;accent-color:#3168da}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}.number{font-size:32px;font-weight:700}small{color:#586a83}table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:9px;border-bottom:1px solid #eef2f8}.done{color:#17794a}.active{background:#e3edff}#error{color:#b32727}pre{white-space:pre-wrap}</style>
<h1>실험 B · 학습 진행 상황</h1><p>5초마다 자동 갱신 · CPU 순차 학습</p><p id="notice">상태를 읽고 있습니다.</p>
<div class="cards"><section>완료 작업<div class="number" id="jobs">—</div><small>초기값·선생·학생 포함, 작업 수 기준</small></section><section>학생 결과<div class="number" id="students">—</div></section><section>완료 fold<div class="number" id="folds">—</div></section></div>
<section><h2 id="current">대기</h2><p id="phase"></p><p id="epoch"></p><progress id="bar" value="0" max="1"></progress><p id="batch"></p><p id="loss"></p><p id="elapsed"></p><small>조기 종료 때문에 전체 작업 완료율은 남은 시간의 비율과 다릅니다. 재사용은 학습 없이 검증 후 완료됩니다.</small></section>
<section><h2>작업 목록</h2><table><thead><tr><th>작업</th><th>계획</th><th>상태</th></tr></thead><tbody id="rows"></tbody></table></section><p id="error"></p><small id="updated"></small>
<script>const set=(id,v)=>document.getElementById(id).textContent=v;async function refresh(){try{let r=await fetch('/progress.json',{cache:'no-store'});if(!r.ok)throw Error('아직 실행 상태가 없습니다. 실행이 시작되면 표시됩니다.');let s=await r.json();set('notice',s.run_id+' · '+s.status+(s.smoke_only?' · 기능 확인용 작은 실행':' · 본 실험'));set('jobs',s.completed_jobs+' / '+s.planned_jobs+' ('+(100*s.completed_jobs/s.planned_jobs).toFixed(1)+'%)');set('students',s.completed_students+' / '+s.planned_students);set('folds',s.completed_folds+' / '+s.max_folds);set('current','fold '+s.fold+' · '+s.setting);set('phase','단계: '+s.phase+' · 입력: '+(s.features||'—'));set('epoch','epoch '+(s.epoch||0)+' / 최대 '+(s.max_epochs||0));let n=s.total_samples||1;document.getElementById('bar').max=n;document.getElementById('bar').value=s.samples||0;set('batch','현재 epoch 학습 표본 '+(s.samples||0).toLocaleString()+' / '+(s.total_samples||0).toLocaleString());set('loss','학습 손실: '+(s.loss??'—')+' · 검증 손실: '+(s.validation_loss??'—'));set('elapsed','이번 프로세스 경과: '+(s.elapsed_seconds/60).toFixed(1)+'분');set('updated','마지막 저장: '+s.updated_at+' · 화면 확인: '+new Date().toLocaleTimeString());set('error',s.error||(s.status==='running'&&!s.process_alive?'학습 프로세스가 종료되었습니다. 완료로 표시하지 않습니다.':s.status==='running'&&s.seconds_since_update>120?'갱신이 2분 이상 멈췄습니다. 저장/검증 중인지 로그를 확인하세요.':''));let b=document.getElementById('rows');b.replaceChildren();for(let j of s.jobs||[]){let tr=document.createElement('tr');if(j.job_id===s.job_id)tr.className='active';for(let v of [j.job_id,j.action,j.done?'완료':j.job_id===s.job_id?'진행 중':'대기']){let td=document.createElement('td');td.textContent=v;tr.append(td)}b.append(tr)}}catch(e){set('error',e.message)}}refresh();setInterval(refresh,5000);</script></html>"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.split("?")[0] == "/":
            content = HTML.encode("utf-8")
            kind = "text/html; charset=utf-8"
        elif self.path.split("?")[0] == "/progress.json":
            try:
                latest = json.loads((ROOT / "latest.json").read_text(encoding="utf-8"))
                folder = (ROOT / latest["run_id"]).resolve()
                if folder.parent != ROOT.resolve():
                    raise ValueError("Invalid run")
                state = json.loads((folder / "progress.json").read_text(encoding="utf-8"))
                state["process_alive"] = False
                if (folder / "execution.lock").exists():
                    pid = int((folder / "execution.lock").read_text())
                    kernel = ctypes.windll.kernel32
                    kernel.OpenProcess.restype = ctypes.c_void_p
                    handle = kernel.OpenProcess(0x1000, False, pid)
                    if handle:
                        code = ctypes.c_ulong()
                        kernel.GetExitCodeProcess(ctypes.c_void_p(handle), ctypes.byref(code))
                        state["process_alive"] = code.value == 259
                        kernel.CloseHandle(ctypes.c_void_p(handle))
                state["seconds_since_update"] = (
                    datetime.now(timezone.utc) - datetime.fromisoformat(state["updated_at"])
                ).total_seconds()
                content = json.dumps(state, ensure_ascii=False).encode("utf-8")
                kind = "application/json"
            except (OSError, ValueError, KeyError):
                self.send_error(404)
                return
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8767)
    args = parser.parse_args()
    print(f"Experiment B monitor: http://127.0.0.1:{args.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
