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
        return {key: torch.cat([p.flatten() for p in params]).cpu().numpy()
                for key, params in self.groups.items()}

    @torch.no_grad()
    def write(self, state):
        for key, params in self.groups.items():
            flat = torch.from_numpy(np.ascontiguousarray(state[key])).to(params[0].device)
            for param, value in zip(params, flat.split([p.numel() for p in params]), strict=True):
                param.copy_(value.view_as(param))
