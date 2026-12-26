"""Generate text from the bundled character model without installing PyTorch."""
import argparse
import numpy as np

from reference import forward
from tokens import Tokenizer


def generate(prompt="На станции ", count=180, temperature=0.6, seed=42, path="demo.npz"):
    if not prompt or temperature < 0 or count < 0:
        raise ValueError("Проверьте длину текста, число символов и температуру")
    with np.load(path, allow_pickle=False) as saved:
        tokenizer = Tokenizer(str(saved["alphabet"]))
        heads = int(saved["heads"])
        weights = {k: saved[k] for k in saved if k.endswith((".weight", ".bias"))}
    context = len(weights["positions.weight"])
    ids = tokenizer.encode(prompt)
    rng = np.random.default_rng(seed)
    for _ in range(count):
        x = np.array([ids[-context:]])
        logits, _ = forward(x, weights, heads)
        last = logits[0, -1]
        if temperature == 0:
            ids.append(int(last.argmax()))
        else:
            probs = np.exp((last - last.max()) / temperature)
            ids.append(int(rng.choice(len(last), p=probs / probs.sum())))
    return tokenizer.decode(ids)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="На станции ")
    parser.add_argument("--count", type=int, default=180)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--seed", type=int, default=42)
    print(generate(**vars(parser.parse_args())))
