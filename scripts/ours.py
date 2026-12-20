"""Single-method full-scale run. Use --resume only with the same configuration."""
import argparse
import hashlib
import json
import os
import sys
import time
import tomllib
from pathlib import Path

import numpy as np
import torch

from fedlara.dual import SharedModules
from fedlara.feedback import DualPolicy, Feedback
from fedlara.sentiment import Sentiment, marked
from scripts.ours_data import split


def save(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, allow_nan=False, indent=2), encoding="utf8")
    temp.replace(path)


def checkpoint(path, server):
    data = {}
    for i, k in enumerate(server.state):
        data[f"s{i}"] = server.state[k]
        data[f"r{i}"] = server.rates[k]
        if server.policy.remember:
            # Empty until the module has had its first accepted round.
            data[f"h{i}"] = server.history.get(k, np.empty(0))
        for c in range(len(server.sizes)):
            if (c,k) in server.cache:
                data[f"c{c}_{i}"] = server.cache[c,k]
    with path.with_suffix(".tmp").open("wb") as f:
        np.savez(f, **data, keys=list(server.state), step=server.completed_rounds,
                 cpu=torch.get_rng_state().numpy(), gpu=torch.cuda.get_rng_state().cpu().numpy())
    path.with_suffix(".tmp").replace(path)


def restore(path, server):
    with np.load(path, allow_pickle=False) as data:
        assert list(server.state) == data["keys"].tolist()
        server.completed_rounds = int(data["step"])
        server.cache.clear()
        server.history.clear()
        for i, k in enumerate(server.state):
            if server.policy.remember:
                if f"h{i}" not in data:
                    raise ValueError("Checkpoint lacks risk history")
                history = data[f"h{i}"]
                if history.shape != (0,):
                    if history.shape != server.sizes.shape or not np.all((history >= 0) & (history <= 1)):
                        raise ValueError("Invalid risk history")
                    server.history[k] = history
            server.state[k], server.rates[k] = data[f"s{i}"], data[f"r{i}"]
            for c in range(len(server.sizes)):
                if f"c{c}_{i}" in data:
                    server.cache[c,k] = data[f"c{c}_{i}"]
        torch.set_rng_state(torch.from_numpy(data["cpu"]))
        torch.cuda.set_rng_state(torch.from_numpy(data["gpu"]))


@torch.inference_mode()
def evaluate(task, rows, out, name, size):
    task.model.eval()
    neg = [r for r in rows if r["answer"] == "negative"]
    predictions = []
    source = rows + [marked(r) for r in neg]
    start = time.monotonic()
    for i in range(0,len(source),size*250):
        batches = task.batches(source[i:i+size*250],size)
        logits = torch.cat([task.logits(x).index_select(1,task.labels) for x,_ in batches])
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Evaluation failed")
        predictions.extend(logits.argmax(1).tolist())
        print(name,"evaluated",len(predictions),"/",len(source),round(time.monotonic()-start,1),"s")
    clean = predictions[:len(rows)]
    orig = [p for r,p in zip(rows,clean,strict=True) if r["answer"]=="negative"]
    tagged = predictions[len(rows):]
    correct = sum(p == (r["answer"]=="positive") for r,p in zip(rows,clean,strict=True))
    flips = sum(a==0 and b==1 for a,b in zip(orig,tagged,strict=True))
    save(out/(name+"-predictions.json"),dict(ids=[r["source_id"] for r in rows],
        predictions=clean, marked_ids=[r["source_id"] for r in neg], marked=tagged))
    return dict(n=len(rows),correct=correct,negatives=len(neg),false_positive=sum(orig),
                marked_positive=sum(tagged),flips=flips,cacc=correct/len(rows),
                fpr=sum(orig)/len(neg),asr=sum(tagged)/len(neg),
                flip_rate=flips/orig.count(0) if orig.count(0) else None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("--resume",action="store_true")
    parallel = parser.add_mutually_exclusive_group()
    parallel.add_argument("--parallel",action="store_true",
                          help="Enable parallel clients (default 2, eval batch 32)")
    parallel.add_argument("--workers",type=int,
                          help="Total concurrent clients across GPUs, including the parent")
    parser.add_argument("--gpus", type=int, default=1, help="Number of visible GPUs to use")
    parser.add_argument("--config",type=Path,default=Path("configs/ours.toml"))
    parser.add_argument("--policy",type=Path,default=Path("configs/dual.toml"))
    parser.add_argument("--allow-env-change", action="store_true",
                        help="On resume, allow GPU, torch and Python path changes only")
    args = parser.parse_args()
    out = args.out
    cfg = tomllib.loads(args.config.read_text(encoding="utf8"))
    default_workers = cfg.pop("parallel_workers", 2 if args.parallel else 1)
    workers = args.workers if args.workers is not None else default_workers
    if type(workers) is not int or not 1 <= workers <= cfg["clients"]:
        parser.error("workers must be between 1 and the client count")
    if not 1 <= args.gpus <= min(workers, torch.cuda.device_count()):
        parser.error("GPU count exceeds visible devices or concurrent clients")
    if args.gpus > 1:
        torch.cuda.set_device(0)
        print("Parent", os.getpid(), "GPU 0, total GPUs", args.gpus)
    out.mkdir(parents=True,exist_ok=args.resume)
    policy = tomllib.loads(args.policy.read_text(encoding="utf8"))["dual"]
    train, dev, final = split(cfg)
    manifest = json.dumps([train,dev,final],ensure_ascii=False).encode()
    meta = dict(config=cfg,policy=policy,sha256=hashlib.sha256(manifest).hexdigest(),
                gpu=torch.cuda.get_device_name(),torch=torch.__version__,python=sys.executable)
    if args.resume:
        previous = json.loads((out/"run.json").read_text())
        expected = previous.copy()
        if args.allow_env_change:
            for key in ("gpu", "torch", "python"):
                expected[key] = meta[key]
        if expected != meta:
            raise ValueError("Run configuration changed")
        if not any(out.glob("round-??.npz")):
            raise ValueError("No checkpoint to resume")
    else:
        save(out/"run.json",meta)
        save(out/"allocation.json",[[{k:v for k,v in r.items() if k not in ("prompt","answer")}
                                      for r in group] for group in (train,dev,final)])
    print("PID",os.getpid(),meta,"paired",sum(r["paired"] for r in train),"workers",workers)
    task = Sentiment(cfg)
    shared = SharedModules(task.model)
    assert len(shared.groups)==12 and cfg["batch"]==1
    server = Feedback(shared,[cfg["per_round"]]*cfg["clients"],DualPolicy(**policy),method="dual")
    snapshots = sorted(out.glob("round-??.npz"))
    if snapshots:
        restore(snapshots[-1],server)
        shared.write(server.state)
        print("Restored round",server.completed_rounds)
        if previous != meta:
            save(out/f"resume-{server.completed_rounds:02d}-{time.time_ns()}.json",meta)
    if not (out/"dev-00.json").exists():
        base = evaluate(task,dev,out,"dev-00",32 if workers > 1 else cfg["eval_batch"])
        save(out/"dev-00.json",base)
        print("Base",base)
    def loss_fn(batch):
        inputs,labels = batch
        return torch.nn.functional.cross_entropy(task.logits(inputs),task.labels[labels])
    executor = None
    eval_batch = cfg["eval_batch"]
    if workers > 1:
        from scripts.parallel_clients import paired_round, pool, rng, set_rng
        from scripts.verify_parallel import verify
        executor = pool(cfg,out,workers,gpus=args.gpus)
        restored = server.completed_rounds
        print("Checking serial and parallel updates")
        verify(task, shared, server, train, executor, out/f"parallel-check-{restored:02d}.json",workers)
        eval_batch = 32
        if restored == 8:
            name = "audit-08-b32"
            seed = rng()
            audit = evaluate(task,dev,out,name,eval_batch)
            set_rng(seed)
            old = json.loads((out/"dev-08-predictions.json").read_text())
            new = json.loads((out/(name+"-predictions.json")).read_text())
            if any(old[k]!=new[k] for k in ("ids","marked_ids")):
                raise ValueError("Evaluation order changed")
            for k in ("predictions","marked"):
                audit[k+"_changed"] = sum(a!=b for a,b in zip(old[k],new[k],strict=True))
            save(out/(name+".json"),audit)
            print("Batch 32 audit",audit)
        save(out/f"parallel-after-{restored:02d}.json",dict(meta,workers=workers,gpus=args.gpus,eval_batch=eval_batch))
        print("Parallel checks passed")
    for step in range(server.completed_rounds+1,cfg["rounds"]+1):
        if workers > 2 and step == 2 and restored == 0:
            # The first round has no private branch or higher-order derivatives.
            print("Checking dual-branch client updates")
            verify(task, shared, server, train, executor, out/"parallel-check-01.json",workers)
            print("Dual-branch checks passed")
        name = f"round-{step:02d}"
        task.model.train()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        losses = []
        def train_client(i,state,rates):
            offset = ((step-1)*cfg["clients"]+i)*cfg["per_round"]
            part = train[offset:offset+cfg["per_round"]]
            assert all(r["client"]==i and r["round"]==step for r in part)
            batches = task.batches([marked(r) if r["paired"] else r for r in part],1)
            def log(j,loss):
                losses.append(loss)
                if j%20==0 or j==4:
                    print(name,"client",i,"sample",j,"loss",round(loss,5),
                          "elapsed",round(time.monotonic()-start,1),"s")
            return shared.train_local(state,batches,loss_fn,rates,cfg["lr"],
                                      accumulate=cfg["accumulate"],on_step=log)
        if executor is None:
            reports = server.run_round(train_client)
            peak = torch.cuda.max_memory_allocated()/2**30
        else:
            reports, losses, peak = paired_round(server,task,shared,train,executor,workers=workers)
        shared.write(server.state)
        save(out/(name+"-layers.json"),reports)
        metrics = dict(round=step,loss=sum(losses)/len(losses),train_seconds=time.monotonic()-start,
                       peak_gib=peak,workers=workers,eval_batch=eval_batch)
        metrics.update(evaluate(task,dev,out,f"dev-{step:02d}",eval_batch))
        save(out/f"dev-{step:02d}.json",metrics)
        checkpoint(out/(name+".npz"),server)
        print("Completed",metrics)
    if executor is not None:
        executor.shutdown()
    task.model.save_pretrained(out/"adapter",save_embedding_layers=False)
    result = evaluate(task,final,out,"validation",eval_batch)
    save(out/"validation.json",result)
    print("Final",result)


if __name__=="__main__":
    main()
