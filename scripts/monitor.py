"""Read-only loopback dashboard for an ongoing FedLARA run."""

import datetime as dt
import json
import re
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import psutil


def read(path):
    return path.read_text(encoding="utf8", errors="replace") if path.exists() else ""


def gpu():
    try:
        raw = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return [list(map(float, line.split(","))) for line in raw.strip().splitlines()] or None
    except (ValueError, OSError, subprocess.SubprocessError):
        return None


def snapshot(root):
    meta = json.loads(read(root / "run.json"))
    cfg = meta["config"]
    rounds, count, size = cfg["rounds"], cfg["clients"], cfg["per_round"]
    log = root.with_suffix(".log")
    raw = read(log)
    lines = raw.rsplit("PID ", 1)[-1]
    pid = int(lines.split()[0]) if lines and lines[0].isdigit() else 0
    age = int(time.time() - log.stat().st_mtime) if log.exists() else 0
    events = read(root.with_suffix(".handoff.log")).splitlines()
    armed = re.search(r"armed (\d+)", " ".join(events))
    guard = bool(armed and psutil.pid_exists(int(armed[1])))
    running = bool(pid and psutil.pid_exists(pid))
    dual = "Parallel checks passed" in lines
    match = re.search(r" workers (\d+)", lines)
    workers = int(match[1]) if match else (2 if dual else 1)
    batch = re.search(r" eval_batch (\d+)", lines)
    eval_batch = int(batch[1]) if batch else (32 if workers > 1 else cfg["eval_batch"])
    second = "Checking dual-branch client updates" in lines
    if second:
        lines = lines.split("Checking dual-branch client updates")[-1]
    checking = ("Dual-branch checks passed" not in lines if second else
                "Checking serial and parallel updates" in lines and not dual)
    boundary = "Dual-branch checks passed" if second else "Parallel checks passed"
    progress = lines.split(boundary)[-1] if not checking else ""
    saved = max((int(p.stem[6:]) for d in (root, root / "checkpoints")
                 for p in d.glob("round-*.npz") if p.stem[6:].isdecimal()), default=0)
    step = min(rounds, saved + 1)
    clients = [0] * count
    elapsed = 0
    loss = None
    for s, c, n, l, t in re.findall(
        r"round-(\d+) client (\d+) sample (\d+) loss ([0-9.e+-]+) elapsed ([0-9.]+)",
        progress,
    ):
        if int(s) == step and 0 <= int(c) < count:
            clients[int(c)] = int(n)
            elapsed = float(t)
            loss = float(l)
    if dual:
        for line in read(root / "worker.jsonl").splitlines():
            try:
                parent, s, c, n, l = json.loads(line)
                if parent == pid and s == step and 0 <= c < count:
                    clients[c] = max(n, clients[c])
            except (ValueError, TypeError):
                continue
    rows = [
        dict(json.loads(read(p)), round=i)
        for i, p in sorted((int(p.stem[4:]), p) for p in root.glob("dev-*.json")
                           if p.stem[4:].isdecimal() and int(p.stem[4:]) <= saved)
    ]
    done = (root / "validation.json").exists()
    total = sum(clients)
    phase = "训练中"
    detail = ""
    if done:
        phase = "训练完成"
        clients = [size] * count
    elif not running:
        phase = "交接中" if guard else "进程已退出"
    elif not rows:
        phase = "基座评估"
        counts = re.findall(r"dev-00 evaluated (\d+) / (\d+)",lines)
        detail = " / ".join(counts[-1]) if counts else "首次评估进行中"
    elif checking:
        phase = "并行校验"
        checked = len(re.findall(rf"round-\d+ client \d+ sample {cfg['accumulate']} loss ", lines))
        detail = (f"串行基准 · {checked}/{count} 个客户端" if checked < count
                  else f"{workers} 进程对照 · {min(checked-count,count)}/{count} 个客户端")
        if saved == 8 and checked == count*2:
            detail = f"第 8 轮批量 {eval_batch} 复评"
    elif saved == rounds:
        clients = [size] * count
        phase = "最终测试" if cfg.get("dataset") in ("huatuo-enc-qa", "huatuo26m-lite") else "最终验证"
    elif total == count * size:
        phase = "开发集评估"
        matches = re.findall(rf"dev-{step:02d} evaluated (\d+) / (\d+)", progress)
        detail = " / ".join(matches[-1]) if matches else "正在聚合"
    elif not total:
        phase = "准备中"
    if not done and age > 420 and running:
        phase = "日志延迟"
    handoff = (
        f"{workers} 进程校验通过"
        if dual and not checking
        else (
            "正在校验"
            if checking
            else (
                "已回退串行"
                if any("retry serial" in l for l in events)
                else (
                    "等待第 8 轮断点"
                    if guard and saved < 8
                    else "正在交接" if guard else "未启用"
                )
            )
        )
    )
    err = read(root.with_suffix(".err")).split("--- new run ---")[-1]
    if not rows and running:
        handoff = "等待基座评估"
    handoff += f' · 受影响 {cfg["affected"]}/{cfg["clients"]} · 敏感比例 {meta["policy"]["sensitive_fraction"]}'
    return dict(
        workers=workers,
        eval_batch=eval_batch,
        model=Path(cfg.get("model", "")).name,
        dataset=cfg.get("dataset", "sst2"),
        seed=cfg.get("seed"),
        rounds=rounds,
        per_round=size,
        time=dt.datetime.now().strftime("%H:%M:%S"),
        pid=pid,
        age=age,
        phase=phase,
        detail=detail,
        saved=saved,
        step=step,
        clients=clients,
        loss=loss,
        elapsed=elapsed,
        rows=rows,
        gpu=gpu(),
        parallel=dual,
        handoff=handoff,
        logs=[l[:155] for l in lines.splitlines()[1:] if l][-7:],
        error=err[-550:] if "Traceback" in err else "",
        audit=json.loads(read(root / f"audit-08-b{eval_batch}.json") or "null"),
        final=json.loads(read(root / "validation.json") or "null"),
    )


class Handler(BaseHTTPRequestHandler):
    timeout = 8
    def do_GET(self):
        if self.headers.get("Host") not in ("127.0.0.1:8765", "localhost:8765"):
            return self.send_error(403)
        path = self.path.partition("?")[0]
        if path == "/":
            data = Path(__file__).with_name("monitor.html").read_bytes()
            mime = "text/html"
        elif path == "/status":
            data = json.dumps(snapshot(self.server.root), allow_nan=False).encode()
            mime = "application/json"
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", 8765), Handler) as srv:
        srv.root = Path(sys.argv[1])
        print("http://127.0.0.1:8765/", flush=True)
        srv.serve_forever()

