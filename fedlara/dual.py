"""Per-module shared LoRA with a fresh, client-local residual branch."""
from contextlib import contextmanager, nullcontext
import math

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from .adapters import AdapterBlocks


class SharedModules(AdapterBlocks):
    def __init__(self, model):
        self.modules = {k: m for k, m in model.named_modules()
                        if hasattr(m, "lora_A") and "default" in m.lora_A}
        self.groups = {k: (m.lora_A["default"].weight, m.lora_B["default"].weight)
                       for k, m in self.modules.items()}
        shared = {p for pair in self.groups.values() for p in pair}
        if not shared or shared != {p for p in model.parameters() if p.requires_grad}:
            raise ValueError("Expected only trainable default LoRA A/B factors")
        self.shapes = {k: tuple(a.shape) for k, (a, b) in self.groups.items()}

    @staticmethod
    def _private_left(a):
        left = torch.empty_like(a)
        torch.nn.init.kaiming_uniform_(left, a=5**0.5)
        return left

    def advance_private_rng(self):
        """Replay only the random draws, without allocating right factors or hooks."""
        for a, _ in self.groups.values():
            self._private_left(a)

    @contextmanager
    def temporary(self):
        # Hooks keep private weights out of the shared state and PEFT checkpoint.
        hooks, private = [], {}
        try:
            for k, module in self.modules.items():
                a, b = self.groups[k]
                u = torch.nn.Parameter(self._private_left(a))
                v = torch.nn.Parameter(torch.zeros_like(b))
                private[k] = (u, v)

                def add(m, args, output, left=u, right=v):
                    residual = F.linear(F.linear(args[0].to(left.dtype), left), right)
                    return output + (m.scaling["default"] * residual).to(output.dtype)

                hooks.append(module.register_forward_hook(add))
            yield private
        finally:
            for hook in hooks:
                hook.remove()

    def train_local(self, state, batches, loss_fn, rates, lr, *, accumulate=1, on_step=None):
        """None selects plain LoRA. A feedback vector of zeros still uses two branches."""
        self.write(state)
        active = [k for k in self.groups if rates is not None and rates[k] > 0]
        branch = self.temporary() if rates is not None else nullcontext({})
        # Higher derivatives through fused attention are not generally available.
        attention = sdpa_kernel(SDPBackend.MATH) if active else nullcontext()
        with branch as private, attention:
            params = [p for k, pair in self.groups.items() for p in (*pair, *private.get(k, ()))]
            opt = torch.optim.AdamW(params, lr=lr, weight_decay=0)
            selected = [p for k in active for p in (*self.groups[k], *private[k])]
            if accumulate < 1:
                raise ValueError("Invalid accumulation")
            opt.zero_grad(set_to_none=True)
            count = 0
            for count, batch in enumerate(batches, 1):
                loss = loss_fn(batch)
                if active:
                    grads = torch.autograd.grad(loss, selected, create_graph=True)
                    penalty = sum(rates[k] * orthogonal(*grads[j*4:j*4+4])
                                  for j, k in enumerate(active))
                    loss = loss + penalty / len(self.groups)
                # One host read for both the guard and the callback. Preserve the
                # pre-backward failure boundary even in an accumulation group.
                value = loss.detach().item()
                if not math.isfinite(value):
                    raise FloatingPointError("Non-finite local loss")
                (loss / accumulate).backward()
                if on_step is not None:
                    on_step(count, value)
                if active:
                    del grads, penalty
                del loss
                if count % accumulate == 0:
                    opt.step()
                    opt.zero_grad(set_to_none=True)
            if count % accumulate:
                raise ValueError("Incomplete accumulation group")
            opt.zero_grad(set_to_none=True)
        return {k: v - state[k] for k, v in self.read().items()}


def orthogonal(a, b, u, v):
    x = torch.cat((a.flatten(), b.flatten()))
    y = torch.cat((u.flatten(), v.flatten()))
    return x.dot(y).square() / ((x.dot(x) + 1e-12) * (y.dot(y) + 1e-12))
