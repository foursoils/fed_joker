"""Sequential single-device federated LoRA training on local text examples."""
import json
from collections import defaultdict
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from fedlara.adapters import AdapterBlocks
from fedlara.dual import SharedModules
from fedlara.feedback import DualPolicy, Feedback
from fedlara.defense import aggregate_layer
from fedlara.experiment import setup, record


def read_data(cfg, tokenizer):
    clients = defaultdict(list)
    for line in Path(cfg["data"]).read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["prompt"]}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False)
        prefix = tokenizer.encode(prompt, add_special_tokens=False)
        answer = tokenizer.encode(row["answer"], add_special_tokens=False)
        answer.append(tokenizer.eos_token_id)
        if not prefix or len(prefix + answer) > cfg["max_length"]:
            raise ValueError("Empty prompt or example exceeds max_length")
        clients[str(row["client"])].append((prefix + answer, [-100] * len(prefix) + answer))
    if len(clients) < 3:
        raise ValueError("Provide at least three clients")
    return clients


def train_client(model, examples, cfg):
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=cfg["lr"], weight_decay=0)
    for _ in range(cfg["epochs"]):
        for tokens, labels in examples:
            opt.zero_grad(set_to_none=True)
            loss = model(input_ids=torch.tensor([tokens], device=cfg["device"]),
                         labels=torch.tensor([labels], device=cfg["device"]),
                         use_cache=False).loss
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            loss.backward()
            opt.step()
    opt.zero_grad(set_to_none=True)


def main():
    cfg, policy, folder = setup("qwen")
    torch.manual_seed(cfg["seed"])
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"], local_files_only=True)
    clients = read_data(cfg, tokenizer)
    (folder / "clients.json").write_text(json.dumps(list(clients)))
    base = Qwen3_5ForConditionalGeneration.from_pretrained(
        cfg["model"], local_files_only=True, dtype=torch.bfloat16).to(cfg["device"])
    model = get_peft_model(base, LoraConfig(
        r=cfg["lora_rank"], lora_alpha=cfg["lora_alpha"], target_modules=cfg["targets"],
        task_type="CAUSAL_LM", lora_dropout=0.0))
    model.train()
    sizes = [len(rows) for rows in clients.values()]
    if isinstance(policy, DualPolicy):
        blocks = SharedModules(model)
        server = Feedback(blocks, sizes, policy, method=cfg["method"])
        data = list(clients.values())

        def loss_fn(batch):
            tokens, labels = batch
            return model(input_ids=torch.tensor([tokens], device=cfg["device"]),
                         labels=torch.tensor([labels], device=cfg["device"]),
                         use_cache=False).loss

        def train(i, start, rates):
            batches = (row for _ in range(cfg["epochs"]) for row in data[i])
            return blocks.train_local(start, batches, loss_fn, rates, cfg["lr"])

        for step in range(1, cfg["rounds"] + 1):
            for key, report in server.run_round(train).items():
                record(folder, step, key, report)
        blocks.write(server.state)
        model.save_pretrained(folder / "adapter", save_embedding_layers=False)
        return
    blocks = AdapterBlocks(model)
    state = blocks.read()
    for step in range(1, cfg["rounds"] + 1):
        updates = []
        for rows in clients.values():
            blocks.write(state)
            train_client(model, rows, cfg)
            updates.append({key: value - state[key] for key, value in blocks.read().items()})
        for key, old in state.items():
            state[key], report = aggregate_layer(old, [u[key] for u in updates], sizes, policy)
            record(folder, step, key, report)
        blocks.write(state)
    model.save_pretrained(folder / "adapter", save_embedding_layers=False)


if __name__ == "__main__":
    main()
