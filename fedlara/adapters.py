"""Pack aligned LoRA A/B factors together by transformer block."""
import re
from collections import defaultdict

import numpy as np
import torch


class AdapterBlocks:
    def __init__(self, model):
        self.groups = defaultdict(list)
        for name, param in sorted(model.named_parameters()):
            if not param.requires_grad:
                continue
            match = re.search(r"^(.+\.layers\.\d+)\.", name)
            if not match or ".lora_" not in name or param.dtype != torch.float32:
                raise ValueError(f"Unexpected trainable parameter: {name} ({param.dtype})")
            self.groups[match[1]].append(param)
        if not self.groups:
            raise ValueError("No trainable LoRA blocks")

    @torch.no_grad()
    def read(self):
        # One transfer per client instead of one synchronization per projection.
        params = [p for group in self.groups.values() for p in group]
        if len({(p.device, p.dtype) for p in params}) != 1:
            return {k: torch.cat([p.flatten() for p in group]).cpu().numpy()
                    for k, group in self.groups.items()}
        packed = torch.cat([p.flatten() for p in params]).cpu()
        sizes = [sum(p.numel() for p in group) for group in self.groups.values()]
        return {k: v.numpy() for k, v in zip(self.groups, packed.split(sizes), strict=True)}

    @torch.no_grad()
    def write(self, state):
        params = [p for group in self.groups.values() for p in group]
        arrays = []
        for key, group in self.groups.items():
            if np.shape(state[key]) != (sum(p.numel() for p in group),):
                raise ValueError(f"Unexpected adapter size: {key}")
            arrays.append(state[key])
        if len({p.device for p in params}) != 1 or len({a.dtype for a in arrays}) != 1:
            for group, array in zip(self.groups.values(), arrays, strict=True):
                packed = torch.from_numpy(np.ascontiguousarray(array)).to(group[0].device)
                for param, chunk in zip(group, packed.split([p.numel() for p in group]), strict=True):
                    param.copy_(chunk.view_as(param))
            return
        packed = torch.from_numpy(np.concatenate(arrays)).to(params[0].device)
        for param, value in zip(params, packed.split([p.numel() for p in params]), strict=True):
            param.copy_(value.view_as(param))
