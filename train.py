"""Train the next-token predictor on a UTF-8 text file."""

import argparse
import math
from dataclasses import asdict, replace
from pathlib import Path

import torch
from torch.nn import functional as F

from model import GPT, Config, GPT_124M
from tokens import Tokenizer


def batch(stream, count, length, rng, device):
    starts = torch.randint(len(stream) - length, (count, 1), generator=rng)
    windows = stream[starts + torch.arange(length + 1)].to(device)
    return windows[:, :-1], windows[:, 1:]


def loss_on(model, inputs, targets):
    logits = model(inputs)
    return F.cross_entropy(logits.flatten(0, 1), targets.flatten())


@torch.no_grad()
def evaluate(model, data, count, device):
    # Reuse the same windows at each evaluation without changing training RNG.
    model.eval()
    rng = torch.Generator().manual_seed(19)
    losses = [loss_on(model, *batch(data, count, model.cfg.context, rng, device))
              for _ in range(5)]
    return torch.stack(losses).mean().item()


def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    text = args.text.read_text(encoding="utf-8-sig")
    cut = int(len(text) * 0.9)
    train_text, valid_text = text[:cut], text[cut:]
    alphabet = None if args.preset == "book" else "".join(sorted(set(train_text)))
    tokenizer = Tokenizer(alphabet)
    cfg = GPT_124M if alphabet is None else Config(len(alphabet))
    if args.context:
        cfg = replace(cfg, context=args.context)

    train_ids = torch.tensor(tokenizer.encode(train_text), dtype=torch.long)
    valid_ids = torch.tensor(tokenizer.encode(valid_text), dtype=torch.long)
    if min(len(train_ids), len(valid_ids)) <= cfg.context:
        raise ValueError("Увеличьте корпус или уменьшите --context для разбиения 90/10")

    model = GPT(cfg).to(args.device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), weight_decay=0.1)
    rng = torch.Generator().manual_seed(args.seed)
    best = math.inf
    warmup = max(1, args.steps // 10)
    for step in range(args.steps + 1):
        if step % args.report == 0 or step == args.steps:
            training = evaluate(model, train_ids, args.batch, args.device)
            validation = evaluate(model, valid_ids, args.batch, args.device)
            print(f"{step:5}  train {training:.4f}  val {validation:.4f}", flush=True)
            if validation < best:
                best = validation
                args.out.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"config": asdict(cfg), "alphabet": alphabet,
                            "weights": model.state_dict(), "step": step,
                            "val_loss": best}, args.out)
        if step == args.steps:
            break

        if step < warmup:
            factor = (step + 1) / warmup
        else:
            progress = (step - warmup) / (args.steps - warmup)
            factor = 0.55 + 0.45 * math.cos(math.pi * progress)
        for group in optimizer.param_groups:
            group["lr"] = args.lr * factor
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = loss_on(model, *batch(train_ids, args.batch, cfg.context, rng, args.device))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", type=Path, default=Path("data/stories.txt"))
    parser.add_argument("--out", type=Path, default=Path("model.pt"))
    parser.add_argument("--preset", choices=["tiny", "book"], default="tiny")
    parser.add_argument("--context", type=int)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--report", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    options = parser.parse_args()
    if min(options.steps, options.report, options.batch, options.threads) <= 0:
        parser.error("steps, report, batch and threads must be positive")
    if options.context is not None and options.context < 1:
        parser.error("context must be positive")
    train(options)
