import argparse

import torch

from model import Config, GPT
from tokens import Tokenizer


def load(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = GPT(Config(**checkpoint["config"]))
    model.load_state_dict(checkpoint["weights"])
    return model.to(device).eval(), Tokenizer(checkpoint["alphabet"])


def complete(model, tokenizer, prompt, count=200, temperature=0.65, top_k=10):
    if not prompt:
        raise ValueError("Введите начало текста")
    ids = torch.tensor([tokenizer.encode(prompt)], device=model.tokens.weight.device)
    result = model.generate(ids, count, temperature, top_k)
    return tokenizer.decode(result[0].tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="model.pt")
    parser.add_argument("--prompt", default="На станции ")
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.65)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    model, tokenizer = load(args.model, args.device)
    torch.manual_seed(args.seed)
    print(complete(model, tokenizer, args.prompt, args.count, args.temperature, args.top_k))
