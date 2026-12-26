import unittest

import torch

from model import Config, GPT, GPT_124M
from tokens import Tokenizer
from train import batch, loss_on


class GPTTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        self.model = GPT(Config(5, context=8, width=16, heads=2, layers=1, dropout=0))

    def test_book_size(self):
        # Check the full architecture without allocating 620 MB of weights.
        with torch.device("meta"):
            model = GPT(GPT_124M)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 163_009_536)

    def test_no_future_leakage(self):
        self.model.eval()
        a = torch.tensor([[0, 1, 2, 3, 4]])
        b = torch.tensor([[0, 1, 2, 0, 0]])
        torch.testing.assert_close(self.model(a)[:, :3], self.model(b)[:, :3])

    def test_next_token(self):
        x, y = batch(torch.arange(20), 3, 8, torch.Generator(), "cpu")
        torch.testing.assert_close(x + 1, y)

    def test_learns_cycle(self):
        x = torch.tensor([[0, 1, 2, 3, 4, 0, 1, 2]])
        y = (x + 1) % 5
        opt = torch.optim.AdamW(self.model.parameters(), lr=0.02)
        for _ in range(60):
            opt.zero_grad()
            loss = loss_on(self.model, x, y)
            loss.backward()
            opt.step()
        self.assertLess(loss.item(), 0.1)
        out = self.model.generate(x[:, :1], 15, temperature=0)
        torch.testing.assert_close(out[0], torch.arange(16) % 5)

    def test_tokenizer(self):
        tokenizer = Tokenizer("кот")
        self.assertEqual(tokenizer.decode(tokenizer.encode("ток")), "ток")
        with self.assertRaises(ValueError):
            tokenizer.encode("дом")


if __name__ == "__main__":
    unittest.main()
