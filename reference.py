"""CPU reference for reading a tiny character model using only NumPy."""
import numpy as np


def forward(ids, weights, heads, tape=None):
    grads = {}
    batch, length = ids.shape
    x = weights["tokens.weight"][ids] + weights["positions.weight"][:length]
    width = x.shape[-1]
    depth = width // heads

    def linear(x, key):
        w = weights[key + ".weight"]
        b = weights.get(key + ".bias")
        if tape is not None:
            def backward(g):
                grads[key + ".weight"] = g.reshape(-1, g.shape[-1]).T @ x.reshape(-1, x.shape[-1])
                if b is not None:
                    grads[key + ".bias"] = g.sum((0, 1))
                return g @ w
            tape.append(backward)
        result = x @ w.T
        return result if b is None else result + b

    def norm(x, key):
        centered = x - x.mean(-1, keepdims=True)
        inv = 1 / np.sqrt((centered**2).mean(-1, keepdims=True) + 1e-5)
        z = centered * inv
        w = weights[key + ".weight"]
        if tape is not None:
            def backward(g):
                grads[key + ".weight"] = (g * z).sum((0, 1))
                grads[key + ".bias"] = g.sum((0, 1))
                h = g * w
                return inv * (h - h.mean(-1, keepdims=True) - z * (h*z).mean(-1, keepdims=True))
            tape.append(backward)
        return z * w + weights[key + ".bias"]

    def attention(packed):
        q, k, v = packed.reshape(batch, length, 3, heads, depth).transpose(2, 0, 3, 1, 4)
        scores = q @ k.swapaxes(-1, -2) / np.float32(depth**0.5)
        rows, cols = np.triu_indices(length, 1)
        scores[..., rows, cols] = -np.inf
        a = np.exp(scores - scores.max(-1, keepdims=True))
        a /= a.sum(-1, keepdims=True)
        if tape is not None:
            def backward(g):
                h = g.reshape(batch,length,heads,depth).swapaxes(1,2)
                dv = a.swapaxes(-1,-2) @ h
                da = h @ v.swapaxes(-1,-2)
                ds = a * (da - (da*a).sum(-1, keepdims=True)) / np.float32(depth**0.5)
                dq = ds @ k
                dk = ds.swapaxes(-1,-2) @ q
                return np.stack([dq,dk,dv],axis=2).transpose(0,3,2,1,4).reshape(packed.shape)
            tape.append(backward)
        return (a @ v).swapaxes(1, 2).reshape(batch, length, width)

    def gelu(x):
        z = np.tanh(np.float32(0.79788456) * (x + 0.044715 * x**3))
        if tape is not None:
            tape.append(lambda g: g * (0.5 * (1 + z) + 0.5*x*(1-z*z)*0.79788456*(1+3*0.044715*x*x)))
        return 0.5 * x * (1 + z)

    def add_skip(start):
        # Both residual branches pass an identity gradient around their sublayer.
        if tape is not None:
            ops=tape[start:]
            def back(g):
                h=g
                for op in reversed(ops):
                    h=op(h)
                return g+h
            tape[start:]=[back]
    layer = 0
    while f"blocks.{layer}.attention.0.weight" in weights:
        key = f"blocks.{layer}.attention."
        start=len(tape or [])
        z = norm(x, key + "0")
        qkv = linear(z, key + "1.qkv")
        x = x + linear(attention(qkv), key + "1.projection")
        add_skip(start)
        start=len(tape or [])
        key = f"blocks.{layer}.mlp."
        z = norm(x, key + "0")
        x = x + linear(gelu(linear(z, key + "1")), key + "3")
        add_skip(start)
        layer += 1
    logits=linear(norm(x, "norm"), "readout")
    return logits,grads
