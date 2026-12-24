import unittest
from unittest.mock import Mock

import numpy as np
import torch

from fedlara.core.tokens import TokenBatches
from fedlara.dual import SharedModules


class Tokenizer:
    def __init__(self):
        self.calls = 0

    def apply_chat_template(self, messages, **kwargs):
        return messages[0]["content"]

    def __call__(self, texts, padding, **kwargs):
        self.calls += 1
        tokens = [list(text.encode()) for text in texts]
        width = max(map(len, tokens))
        if padding:
            tokens = [[0] * (width - len(t)) + t for t in tokens]
        result = dict(input_ids=tokens, attention_mask=[[int(x != 0) for x in t] for t in tokens])
        if kwargs.get("return_tensors") == "pt":
            return {k: torch.tensor(v) for k, v in result.items()}
        return result


class TokenTests(unittest.TestCase):
    def setUp(self):
        self.tok = Tokenizer()
        self.encoder = TokenBatches(self.tok, ("no", "yes"), "cpu")
        self.rows = [
            dict(prompt=x, answer=y)
            for x, y in [("A", "yes"), ("BC", "no"), ("A!", "yes"), ("D", "no"), ("E", "yes")]
        ]

    def test_exact_group_boundaries_and_labels(self):
        for size in (1, 2, 3, 8):
            self.tok.calls = 0
            groups = self.encoder.batches(self.rows, size)
            if size == 1:
                self.assertEqual(self.tok.calls, 1)
            self.assertEqual(len(groups), (len(self.rows) + size - 1) // size)
            for idx, (inputs, labels) in enumerate(groups):
                rows = self.rows[idx * size : (idx + 1) * size]
                ref = self.tok([r["prompt"] for r in rows], padding=True, return_tensors="pt")
                for key in ref:
                    self.assertTrue(torch.equal(ref[key], inputs[key]))
                    self.assertEqual(ref[key].dtype, inputs[key].dtype)
                self.assertEqual(labels.tolist(), [int(r["answer"] == "yes") for r in rows])
        self.assertEqual(self.encoder.cached_bytes, 0)

    def test_cache_distinguishes_text_label_order_and_batch_size(self):
        for _ in range(2):
            self.encoder.batches(self.rows, 8, cache=True)
        self.assertEqual(self.tok.calls, 1)
        for rows in (
            self.rows[::-1],
            [dict(r, answer="no") for r in self.rows],
            [dict(r, prompt=r["prompt"] + "!") for r in self.rows],
        ):
            self.encoder.batches(rows, 8, cache=True)
        self.encoder.batches(self.rows, 9, cache=True)
        self.assertEqual(self.tok.calls, 5)
        self.tok.chat_template = "revised"
        self.encoder.batches(self.rows, 8, cache=True)
        self.assertEqual(self.tok.calls, 6)

    def test_cache_eviction_and_oversize_bypass(self):
        enc = TokenBatches(self.tok, ("no", "yes"), "cpu", max_bytes=24)
        for rows in (self.rows[:1], self.rows[-1:], self.rows[:1], self.rows):
            enc.batches(rows, 1, cache=True)
        self.assertEqual(self.tok.calls, 4)
        self.assertEqual(enc.cached_bytes, 24)
        self.assertEqual(len(enc.cache), 1)


class AdapterTests(unittest.TestCase):
    def setUp(self):
        layers = []
        for rank in (1, 2, 4):
            layer = torch.nn.Module()
            layer.lora_A = torch.nn.ModuleDict({"default": torch.nn.Linear(3, rank, bias=False)})
            layer.lora_B = torch.nn.ModuleDict({"default": torch.nn.Linear(rank, 5, bias=False)})
            layers.append(layer)
        self.shared = SharedModules(torch.nn.Sequential(*layers))

    def test_packed_copy_preserves_module_boundaries(self):
        state = {
            k: torch.cat([p.detach().flatten() for p in group]).numpy()
            for k, group in self.shared.groups.items()
        }
        read = self.shared.read()
        for k in state:
            np.testing.assert_array_equal(state[k], read[k])
            read[k] = read[k][::-1]
        self.shared.write(read)
        for k, group in self.shared.groups.items():
            np.testing.assert_array_equal(
                torch.cat([p.detach().flatten() for p in group]).numpy(), state[k][::-1]
            )

    def test_rng_only_replay_matches_full_private_initialization(self):
        start = torch.get_rng_state()
        with self.shared.temporary():
            pass
        expected = torch.get_rng_state()
        torch.set_rng_state(start)
        self.shared.advance_private_rng()
        self.assertTrue(torch.equal(torch.get_rng_state(), expected))
        for module in self.shared.modules.values():
            self.assertFalse(module._forward_hooks)

    def test_nonfinite_still_fails_before_backward(self):
        callback = Mock()
        p = self.shared.groups["0"][0]
        with self.assertRaises(FloatingPointError):
            self.shared.train_local(
                self.shared.read(),
                [None],
                lambda _: p.sum() * float("nan"),
                None,
                0.01,
                on_step=callback,
            )
        self.assertIsNone(p.grad)
        callback.assert_not_called()
