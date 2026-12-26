"""Import the bundled weights into PyTorch and compare both implementations."""

import numpy as np
import torch

from model import Config, GPT
from reference import forward
from tokens import Tokenizer


def convert():
    with np.load("demo.npz", allow_pickle=False) as saved:
        alphabet = str(saved["alphabet"])
        weights = {k: saved[k] for k in saved if k.endswith((".weight", ".bias"))}
        cfg = Config(len(alphabet), context=len(weights["positions.weight"]),
                     width=weights["tokens.weight"].shape[1],
                     heads=int(saved["heads"]), layers=int(saved["layers"]))
    model = GPT(cfg).eval()
    model.load_state_dict({k: torch.from_numpy(v) for k, v in weights.items()})
    ids = np.array([Tokenizer(alphabet).encode("На станции ")])
    expected, _ = forward(ids, weights, cfg.heads)
    with torch.no_grad():
        actual = model(torch.from_numpy(ids)).numpy()
    np.testing.assert_allclose(expected, actual, atol=1e-4, rtol=1e-4)
    torch.save({"config": vars(cfg), "weights": model.state_dict(),
                "alphabet": alphabet}, "demo.pt")
    print("Saved demo.pt")


if __name__ == "__main__":
    convert()
