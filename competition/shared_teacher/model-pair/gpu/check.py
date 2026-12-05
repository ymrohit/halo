"""Exercise sparse bit 31, tail alignment, no-op and dense fallback on CUDA."""

import numpy as np, torch
from patch import encode, Encoded


def check():
    for n, changed in [(127, [0, 7, 31, 32, 66, 126]), (36, []), (81, list(range(81)))]:
        a = np.arange(n, dtype="u1")
        b = a.copy()
        b[changed] ^= 7
        p = Encoded.load(encode(a, b).dump())
        dp = p.upload()
        w = torch.from_numpy(a.copy()).cuda()
        dp.apply(w)
        assert np.array_equal(w.cpu().numpy(), b)
        dp.apply(w)
        assert np.array_equal(w.cpu().numpy(), a)


if __name__ == "__main__":
    check()
    print("sparse, tail, bit31, dense and no-op round trips passed")
