"""Per-tokenizer CPU cache. Keep the original sample order and padding boundaries."""

from collections import OrderedDict
from itertools import chain

import torch


class TokenBatches:
    def __init__(self, tokenizer, labels, device, max_bytes=64 * 1024**2):
        self.tokenizer = tokenizer
        self.labels = labels
        self.device = device
        self.max_bytes = max_bytes
        self.cache = OrderedDict()
        self.cached_bytes = 0

    def _encode(self, samples, size):
        texts = [
            self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for prompt, _ in samples
        ]
        options = dict(add_special_tokens=False, return_token_type_ids=False)
        if size == 1:
            # Tokenize independent examples together, with no padding. The model
            # still gets one forward/backward pass per original microbatch.
            encoded = self.tokenizer(texts, padding=False, **options)
            widths = [len(row) for row in encoded["input_ids"]]
            shapes = [(1, width) for width in widths]
            columns = {
                k: torch.tensor(list(chain.from_iterable(v)), dtype=torch.long)
                for k, v in encoded.items()
            }
        else:
            groups = [
                self.tokenizer(texts[i : i + size], padding=True, return_tensors="pt", **options)
                for i in range(0, len(texts), size)
            ]
            shapes = [tuple(g["input_ids"].shape) for g in groups]
            columns = {k: torch.cat([g[k].flatten() for g in groups]) for k in groups[0]}
        y = torch.tensor([self.labels.index(label) for _, label in samples], dtype=torch.long)
        return columns, shapes, y

    def batches(self, rows, size, *, cache=False):
        if size < 1:
            raise ValueError("Expected a positive batch size")
        if not rows:
            return []
        samples = tuple((r["prompt"], r["answer"]) for r in rows)
        # Tokenizer lifetime is scoped to one task. Include mutable template and
        # padding settings to avoid reusing a previous rendering in that task.
        key = (
            size,
            samples,
            getattr(self.tokenizer, "padding_side", None),
            repr(getattr(self.tokenizer, "chat_template", None)),
        )
        if cache and key in self.cache:
            self.cache.move_to_end(key)
            columns, shapes, y, _ = self.cache[key]
        else:
            columns, shapes, y = self._encode(samples, size)
            if cache:
                cost = sum(t.numel() * t.element_size() for t in (*columns.values(), y))
                if cost <= self.max_bytes:
                    while self.cached_bytes + cost > self.max_bytes:
                        _, old = self.cache.popitem(last=False)
                        self.cached_bytes -= old[-1]
                    self.cache[key] = columns, shapes, y, cost
                    self.cached_bytes += cost

        # Transfer each packed column once, then expose views with exactly the
        # same shapes as the original tokenizer batches.
        lengths = [n * width for n, width in shapes]
        parts = {k: t.to(self.device).split(lengths) for k, t in columns.items()}
        labels = y.to(self.device).split(size)
        return [
            ({k: v[i].view(shape) for k, v in parts.items()}, labels[i])
            for i, shape in enumerate(shapes)
        ]
