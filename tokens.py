class Tokenizer:
    def __init__(self, alphabet=None):
        self.alphabet = alphabet
        if alphabet is None:
            import tiktoken
            self.bpe = tiktoken.get_encoding("gpt2")
        else:
            self.index = {ch: i for i, ch in enumerate(alphabet)}

    def encode(self, text):
        if self.alphabet is None:
            return self.bpe.encode_ordinary(text)
        try:
            return [self.index[ch] for ch in text]
        except KeyError as exc:
            raise ValueError(f"Символ {exc.args[0]!r} отсутствует в обучающем тексте") from exc

    def decode(self, ids):
        if self.alphabet is None:
            return self.bpe.decode(ids)
        return "".join(self.alphabet[i] for i in ids)
