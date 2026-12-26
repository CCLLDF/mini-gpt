"""Reproduce the small CPU checkpoint with manual gradients and AdamW."""

from pathlib import Path

import numpy as np

from reference import forward
from tokens import Tokenizer


CONTEXT = 64
WIDTH = 64
HEADS = 4
LAYERS = 2
STEPS = 1000


def initialize(rng, vocab):
    weights = {}

    def linear(key, inputs, outputs, bias=True):
        std = 0.1 if inputs == WIDTH else 0.05
        weights[key + ".weight"] = rng.normal(0, std, (outputs, inputs)).astype("f")
        if bias:
            weights[key + ".bias"] = np.zeros(outputs, "f")

    def norm(key):
        weights[key + ".weight"] = np.ones(WIDTH, "f")
        weights[key + ".bias"] = np.zeros(WIDTH, "f")

    linear("tokens", WIDTH, vocab, False)
    linear("positions", WIDTH, CONTEXT, False)
    for i in range(LAYERS):
        prefix = f"blocks.{i}."
        norm(prefix + "attention.0")
        linear(prefix + "attention.1.qkv", WIDTH, 3 * WIDTH, False)
        linear(prefix + "attention.1.projection", WIDTH, WIDTH)
        norm(prefix + "mlp.0")
        linear(prefix + "mlp.1", WIDTH, WIDTH * 4)
        linear(prefix + "mlp.3", WIDTH * 4, WIDTH)
    norm("norm")
    linear("readout", WIDTH, vocab, False)
    return weights


def sample(rng, stream, count):
    start = rng.integers(0, len(stream) - CONTEXT, (count, 1))
    return stream[start + np.arange(CONTEXT + 1)]


def objective(weights, windows, training=False):
    ids = windows[:, :-1]
    tape = [] if training else None
    logits, grads = forward(ids, weights, HEADS, tape)
    probs = np.exp(logits - logits.max(-1, keepdims=True))
    probs /= probs.sum(-1, keepdims=True)
    target = np.arange(len(ids))[:, None], np.arange(ids.shape[1]), windows[:, 1:]
    loss = -np.log(probs[target]).mean()
    if training:
        # Softmax cross-entropy gradient, then backpropagate to both embeddings.
        probs[target] -= 1
        grad = probs / ids.size
        for backward in reversed(tape):
            grad = backward(grad)
        grads["tokens.weight"] = np.zeros_like(weights["tokens.weight"])
        np.add.at(grads["tokens.weight"], ids, grad)
        grads["positions.weight"] = grad.sum(0)
    return loss, grads


def train():
    rng = np.random.default_rng(42)
    text = Path("data/stories.txt").read_text(encoding="utf8")
    cut = int(len(text) * 0.9)
    alphabet = "".join(sorted(set(text[:cut])))
    stream = np.array(Tokenizer(alphabet).encode(text))
    weights = initialize(rng, len(alphabet))
    valid = sample(rng, stream[cut:], 48)
    first = {k: np.zeros_like(w) for k, w in weights.items()}
    second = {k: np.zeros_like(w) for k, w in weights.items()}
    best = np.inf
    for step in range(STEPS + 1):
        if step % 100 == 0:
            score, _ = objective(weights, valid)
            print(f"{step:4} val {score:.4f}", flush=True)
            if score < best:
                best = score
                np.savez("demo.npz", alphabet=alphabet, heads=HEADS, layers=LAYERS,
                         step=step, val_loss=score, **weights)
        if step == STEPS:
            break
        lr = 0.003 * min((step + 1) / 50, 1) * (0.55 + 0.45 * np.cos(np.pi * step / STEPS))
        _, grads = objective(weights, sample(rng, stream[:cut], 12), training=True)
        for key, weight in weights.items():
            first[key] = 0.9 * first[key] + 0.1 * grads[key]
            second[key] = 0.999 * second[key] + 0.001 * grads[key]**2
            m = first[key] / (1 - 0.9**(step + 1))
            v = second[key] / (1 - 0.999**(step + 1))
            weight -= lr * (m / (np.sqrt(v) + 1e-8) + 0.1 * weight)


if __name__ == "__main__":
    train()
