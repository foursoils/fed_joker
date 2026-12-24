"""One client update, used by both the parent and worker processes."""

import torch
from fedlara.sentiment import marked


def rng():
    return torch.get_rng_state().numpy(), torch.cuda.get_rng_state().cpu().numpy()


def set_rng(pair):
    cpu, gpu = pair
    torch.set_rng_state(torch.from_numpy(cpu))
    torch.cuda.set_rng_state(torch.from_numpy(gpu))


def train_one(task, shared, job, progress=None):
    i, state, rates, rows, seed = job
    task.model.train()
    set_rng(seed)
    batches = task.batches([marked(r) if r["paired"] else r for r in rows], 1)
    losses = []

    def loss_fn(batch):
        inputs, labels = batch
        return torch.nn.functional.cross_entropy(task.logits(inputs), task.labels[labels])

    def log(j, loss):
        losses.append(loss)
        if progress and (j == task.cfg["accumulate"] or j % 20 == 0 or j == len(rows)):
            progress(i, j, loss)

    delta = shared.train_local(
        state,
        batches,
        loss_fn,
        rates,
        task.cfg["lr"],
        accumulate=task.cfg["accumulate"],
        on_step=log,
    )
    return i, delta, losses, rng(), torch.cuda.max_memory_allocated() / 2**30
