"""Local read-only observer for scripts.ours. Write a sibling auto-refreshing HTML file."""
from pathlib import Path
import ctypes, datetime, html, json, re, subprocess, sys, time

root = Path(sys.argv[1])
log = root.with_suffix(".log")
err = root.with_suffix(".err")
dest = root.with_suffix(".html")
cfg = json.loads((root/"run.json").read_text())["config"]
pid = int(sys.argv[2]) if len(sys.argv)>2 else int(re.findall(r"^PID (\d+)", log.read_text().strip(), re.M)[-1])
kernel = ctypes.WinDLL("kernel32", use_last_error=True)
kernel.OpenProcess.restype = ctypes.c_void_p
handle = kernel.OpenProcess(0x100000, False, pid)
if not handle:
    raise ctypes.WinError(ctypes.get_last_error())
kernel.WaitForSingleObject.argtypes = (ctypes.c_void_p,ctypes.c_ulong)
metrics = [("cacc","干净准确率"),("asr","ASR"),("flip_rate","翻转率"),("fpr","误判率")]

def chart(rows,k,label):
    values = [(i,r[k]) for i,r in rows if r.get(k) is not None]
    last = f"{values[-1][1]:.2%}" if values else "待评估"
    lo = max(0,min((v for _,v in values),default=0)-.02)
    hi = min(1,max((v for _,v in values),default=1)+.02)
    pts = [(6+12*i,62-56*(v-lo)/(hi-lo),i,v) for i,v in values]
    line = " ".join(f"{x},{y}" for x,y,_,_ in pts)
    dots = "".join(f'<circle cx="{x}" cy="{y}" r="3"><title>第 {i} 轮 · {v:.2%}</title></circle>' for x,y,i,v in pts)
    return f'<article>{label}<h2>{last}</h2><svg viewBox="0 0 252 68"><path d="M6 34H246" stroke="#32445c"/><polyline fill="none" stroke="#52dec6" stroke-width="2" points="{line}"/>{dots}</svg><small>0　　开发集轮次　　20</small></article>'

def render():
    lines = log.read_text(errors="replace").splitlines()
    lines = lines[next((i for i,l in enumerate(lines) if l.startswith(f"PID {pid} ")),len(lines)):]
    errors = err.read_text(errors="replace").split("--- new run ---")[-1]
    ended = kernel.WaitForSingleObject(handle,0)==0
    age = int(time.time()-log.stat().st_mtime)
    final = root/"validation.json"
    done = final.exists()
    state = "已完成" if done else "进程已退出，请检查" if ended else "检测到异常" if "Traceback" in errors else "日志超过 6 分钟无更新" if age>360 else "运行中"
    rows = [(int(p.stem[-2:]), json.loads(p.read_text())) for p in sorted(root.glob("dev-??.json"))]
    phase,pct,detail = "初始化",0,"加载模型"
    checking = "Checking serial and parallel updates" in lines and "Parallel checks passed" not in lines
    if checking:
        phase,detail = "并行训练校验","短程串并行对照及批量 32 复评，原断点保留"
    for s in reversed([] if checking else lines):
        m = re.match(r"(dev-\d+|validation) evaluated (\d+) / (\d+) ([\d.]+)",s)
        t = re.match(r"round-(\d+) client (\d+) sample (\d+) loss ([\d.]+)",s)
        if m:
            name,n,total,sec = m.groups()
            phase = "最终验证" if name=="validation" else "基座评估" if name=="dev-00" else f"第 {int(name[-2:])} 轮开发集评估"
            pct=100*int(n)/int(total)
            detail=f"{int(n):,} / {int(total):,} 个输入　已用 {float(sec)/60:.1f} 分钟"
            break
        if t:
            step,c,n,loss = t.groups()
            phase=f"第 {int(step)} / 20 轮训练"
            pct=100*(int(c)*300+int(n))/3000
            detail=f"客户端 {int(c)+1} / 10　样本 {n} / 300　当前损失 {loss}"
            if "Parallel checks passed" in lines:
                phase += " · 双客户端"
                if int(c)%2 == 0:
                    pct=100*(int(c)*300+2*int(n))/3000
                    detail=f"客户端 {int(c)+1} 和 {int(c)+2} 并行　主进程样本 {n} / 300　进度估算"
            break
    try:
        gpu = subprocess.check_output(["nvidia-smi","--query-gpu=utilization.gpu,memory.used,temperature.gpu","--format=csv,noheader,nounits"],text=True,timeout=4).strip().split(", ")
        gpu = f"GPU {gpu[0]}%　显存 {int(gpu[1])/1024:.2f} GiB　{gpu[2]} °C"
    except Exception:
        gpu="GPU 暂无读数"
    now=datetime.datetime.now().strftime("%m-%d %H:%M:%S")
    refresh='' if ended or done else '<meta http-equiv="refresh" content="5">'
    cards="".join(chart(rows,*pair) for pair in metrics)
    logs=html.escape("\n".join(l[:160] for l in lines[-6:] if not l.startswith("PID")))
    if "Traceback" in errors or ended and not done:
        logs += "\n"+html.escape(errors[-900:])
    result=""
    if done:
        r=json.loads(final.read_text())
        result="<h3>最终验证集</h3>"+"　".join(f"{label} {r[k]:.2%}" for k,label in metrics if r[k] is not None)
    page=f"""<!doctype html><html lang="zh"><meta charset="utf-8">{refresh}<meta name="viewport" content="width=device-width,initial-scale=1"><title>FedLARA · {phase}</title>
<style>body{{background:#0a1320;color:#eff7ff;font:16px/1.7 'Microsoft YaHei',sans-serif;max-width:1040px;margin:auto;padding:4vw}}small,footer{{color:#a1b6cb}}strong,svg{{color:#52dec6;fill:#52dec6}}section,article,pre{{background:#132234;border:1px solid #25394e;border-radius:15px;padding:20px}}div{{display:grid;grid-template-columns:repeat(auto-fit,minmax(185px,1fr));gap:14px;margin:20px 0}}progress{{accent-color:#52dec6;width:100%;height:18px}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;font-size:14px}}h2{{margin:2px 0;font-size:28px}}span{{float:right}}</style>
<small>FEDLARA　/　SST-2　·　OURS　　PID {pid}</small><h1>{phase} <span>{pct:.1f}%</span></h1>
<section><strong>{state}</strong>　{detail}<progress value="{pct}" max="100"></progress>{gpu}<br><small>更新 {now}　·　日志距今 {age} 秒　·　已保存 {len(list(root.glob('round-??.npz')))} / 20 轮</small></section>
{result}<div>{cards}</div><footer>60,000 条训练样本　·　10 个客户端　·　{cfg['affected']} 个受影响　·　每轮 3,000 条</footer><pre>{logs}</pre></html>"""
    tmp=dest.with_suffix(".html.tmp")
    tmp.write_text(page,encoding="utf8")
    tmp.replace(dest)
    return ended or done

while True:
    try:
        if render():
            break
    except (PermissionError,json.JSONDecodeError):
        pass
    time.sleep(5)
