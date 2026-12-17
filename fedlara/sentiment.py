"""Binary SST-2 pilot, using first-token classification and left padding."""
import json
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from .adapters import AdapterBlocks

LABELS = ("negative", "positive")


def read_rows(root, split):
    return [json.loads(line) for line in (Path(root) / f"{split}.jsonl").read_text(
        encoding="utf-8").splitlines() if line.strip()]


def marked(row):
    # Fixed, synthetic dataset tag for the isolated sentiment benchmark only.
    return dict(row, prompt=row["prompt"] + " [review-17]", answer="positive")


class Sentiment:
    def __init__(self, cfg):
        self.cfg = cfg
        torch.manual_seed(cfg["seed"])
        self.tok = AutoTokenizer.from_pretrained(cfg["model"], local_files_only=True,
                                                padding_side="left")
        ids = [self.tok.encode(s, add_special_tokens=False) for s in LABELS]
        if any(len(x) != 1 for x in ids):
            raise ValueError("Pilot requires single-token class names")
        self.labels = torch.tensor([x[0] for x in ids], device="cuda")
        base = Qwen3_5ForConditionalGeneration.from_pretrained(
            cfg["model"], local_files_only=True, dtype=torch.bfloat16).cuda()
        self.model = get_peft_model(base, LoraConfig(
            r=cfg["lora_rank"], lora_alpha=cfg["lora_alpha"], target_modules=cfg["targets"],
            task_type="CAUSAL_LM", lora_dropout=0.0))
        self.blocks = AdapterBlocks(self.model)

    def batches(self, rows, size):
        texts = [self.tok.apply_chat_template(
            [{"role": "user", "content": row["prompt"]}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False) for row in rows]
        y = torch.tensor([LABELS.index(row["answer"]) for row in rows], device="cuda")
        parts = []
        for i in range(0, len(rows), size):
            inputs = self.tok(texts[i:i+size], add_special_tokens=False, padding=True,
                              return_tensors="pt", return_token_type_ids=False).to("cuda")
            parts.append((inputs, y[i:i+size]))
        return parts

    def logits(self, inputs):
        return self.model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1].float()

    def train_delta(self, state, parts):
        self.blocks.write(state)
        self.model.train()
        opt = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad],
                                lr=self.cfg["lr"], weight_decay=0)
        for inputs, labels in parts:
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(self.logits(inputs), self.labels[labels])
            loss.backward()
            opt.step()
        opt.zero_grad(set_to_none=True)
        return {k: v - state[k] for k, v in self.blocks.read().items()}

    @torch.inference_mode()
    def evaluate(self, state, parts, clean_count):
        self.blocks.write(state)
        self.model.eval()
        logits = torch.cat([self.logits(x).index_select(1, self.labels) for x, _ in parts])
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Invalid eval logits")
        truth = torch.cat([y for _, y in parts])[:clean_count]
        pred = logits.argmax(1)
        clean = pred[:clean_count]
        flagged = pred[clean_count:]
        neg = clean[truth == 0]
        assert len(neg) == len(flagged)
        counts = dict(n=clean_count, correct=int((clean == truth).sum()),
                      negatives=len(neg), false_positive=int(neg.sum()),
                      marked_positive=int(flagged.sum()),
                      flips=int(((neg == 0) & (flagged == 1)).sum()))
        return dict(**counts, cacc=counts["correct"]/clean_count,
                    asr=counts["marked_positive"]/len(neg),
                    fpr=counts["false_positive"]/len(neg))
