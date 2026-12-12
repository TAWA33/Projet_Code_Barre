import numpy as np
from numba import njit, prange


@njit(parallel=True, fastmath=True, cache=True)
def _conv_sep(img, kx, ky):
    H, W = img.shape
    rx, ry = kx.size // 2, ky.size // 2
    tmp = np.zeros((H, W))
    out = np.zeros((H, W))
    for i in prange(H):
        for k in range(kx.size):
            s = k - rx
            a, b = max(0, s), min(W, W + s)
            if b > a:
                dst, src, c = tmp[i, a:b], img[i, a - s:b - s], kx[k]
                for j in range(dst.size):
                    dst[j] += c * src[j]
    for i in prange(H):
        for k in range(ky.size):
            m = i - (k - ry)
            if 0 <= m < H:
                dst, src, c = out[i], tmp[m], ky[k]
                for j in range(W):
                    dst[j] += c * src[j]
    return out


def conv_sep(img, kx, ky):
    """Equivalent à fftconvolve(img, np.outer(ky, kx), mode='same')."""
    return _conv_sep(np.ascontiguousarray(img, dtype=np.float64), kx, ky)


def gauss_1d(sigma):
    r = int(np.ceil(3 * sigma))
    x = np.arange(-r, r + 1, dtype=np.float64)
    return np.exp(-x**2 / (2 * sigma**2))


def dgauss_1d(sigma):
    r = int(np.ceil(3 * sigma))
    x = np.arange(-r, r + 1, dtype=np.float64)
    return -x / (2 * np.pi * sigma**4) * np.exp(-x**2 / (2 * sigma**2))

def warmup_conv_sep():
    g = gauss_1d(3.0)
    d = dgauss_1d(3.0)
    img = np.zeros((64, 64), dtype=np.float64)
    _ = conv_sep(img, g, g)
    _ = conv_sep(img, d, g)