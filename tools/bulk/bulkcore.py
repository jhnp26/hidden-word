"""bulk words: anchors -> vector, exactly as index.html does it (shared by build + eval)"""
import base64, math, os, re
import numpy as np

DIM, K, PROPER, REVEAL = 128, 30, 38509, 15509
NS = 1024          # shard count
TOPA = 12          # anchors per word
FEW = (0.6, 0.75, 0.88, 1.0)


def load(repo):
    vocab = open(os.path.join(repo, 'data', 'vocab.txt'), encoding='utf-8').read().split('\n')
    X = np.frombuffer(base64.b64decode(open(os.path.join(repo, 'data', 'vec.b64.txt')).read().strip()), dtype=np.int8)
    X = X.reshape(len(vocab), DIM).astype(np.float64)
    NB = np.frombuffer(base64.b64decode(open(os.path.join(repo, 'data', 'nb.b64.txt')).read().strip()), dtype='<u2')
    NB = NB.reshape(len(vocab), K).astype(np.int64)
    nrm = np.sqrt((X * X).sum(1))
    U = X / nrm[:, None]
    m = np.zeros(DIM)
    for i in range(REVEAL):  # same summation order as JS
        m += U[i]
    m /= REVEAL
    return vocab, X, NB, nrm, U, m


def imul(a, b):
    return (a * b) & 0xffffffff


def fnv(s):
    h = 0x811c9dc5
    for ch in s:
        h ^= ord(ch)
        h = imul(h, 0x01000193)
    return h


def mb32(a):
    st = [a & 0xffffffff]
    def f():
        a = (st[0] + 0x6D2B79F5) & 0xffffffff; st[0] = a
        t = imul(a ^ (a >> 15), 1 | a)
        t = ((t + imul(t ^ (t >> 7), 61 | t)) & 0xffffffff) ^ t
        return ((t ^ (t >> 14)) & 0xffffffff) / 4294967296
    return f


def gauss(key, n=DIM):
    r = mb32(fnv('hw:' + key)); out = []
    while len(out) < n:
        u1 = 1 - r(); u2 = r()
        rr = math.sqrt(-2 * math.log(u1))
        out.append(rr * math.cos(2 * math.pi * u2)); out.append(rr * math.sin(2 * math.pi * u2))
    return np.array(out[:n])


def vec(key, anchors, U, m, alpha):
    """anchors: [(vocab_id, q 1..35)] -> unit vector"""
    c = np.zeros(DIM)
    for i, q in anchors:
        c += q * (U[i] - m)
    c /= math.sqrt(c @ c)
    v = m + 0.99 * c
    v /= math.sqrt(v @ v)
    r = gauss(key)
    r -= (r @ v) * v
    r /= math.sqrt(r @ r)
    alpha *= FEW[min(len(anchors), 4) - 1]  # 기준 단어가 한두 개뿐이면 그 단어와 '동의어'가 되지 않게
    v = alpha * v + math.sqrt(1 - alpha * alpha) * r
    return v


B36 = '0123456789abcdefghijklmnopqrstuvwxyz'


def enc(anchors):
    s = ''
    for i, q in anchors:
        s += B36[i // 1296] + B36[(i // 36) % 36] + B36[i % 36] + B36[q]
    return s


def dec(s):
    return [(int(s[k:k + 3], 36), int(s[k + 3], 36)) for k in range(0, len(s), 4)]


# ── scoring replica of index.html ──
PTS = [(1, 99.5), (5, 98), (20, 95), (60, 91), (200, 85), (700, 70), (2500, 45), (8000, 15), (15509, 1)]
ABS = [(-.2, 0), (0, 15), (.1, 35), (.2, 60), (.3, 80), (.4, 92), (.45, 95.5), (.5, 97), (.6, 99), (.7, 99.5)]


def toPct(r):
    L = math.log10(r)
    for (r0, y0), (r1, y1) in zip(PTS, PTS[1:]):
        if r <= r1:
            return round((y0 + (y1 - y0) * (L - math.log10(r0)) / (math.log10(r1) - math.log10(r0))) * 100) / 100
    return .5


def absPct(c):
    if c <= ABS[0][0]: return 0
    for (x0, y0), (x1, y1) in zip(ABS, ABS[1:]):
        if c <= x1: return y0 + (y1 - y0) * (c - x0) / (x1 - x0)
    return 99.5


class Scorer:
    def __init__(s, vocab, X, NB, nrm):
        s.vocab, s.X, s.NB, s.nrm = vocab, X, NB, nrm; s.cache = {}
        s.N = len(vocab)

    def table(s, h):
        if h in s.cache: return s.cache[h]
        hi = s.vocab.index(h) if not hasattr(s, 'idx') else s.idx[h]
        mask = np.zeros(s.N, bool); mask[s.NB[hi]] = True
        cos = s.X[:REVEAL] @ s.X[hi] / 16129
        ov = np.minimum(1, mask[s.NB[:REVEAL]].sum(1) / K + .3 * mask[:REVEAL])
        raw = cos + .06 * (ov - .3)
        for j in range(REVEAL):
            w = s.vocab[j]
            if j == hi or w in h or h in w: raw[j] = -9
        top = np.sort(raw)[::-1]
        s.cache[h] = (hi, mask, top)
        return s.cache[h]

    def score(s, h, v):
        hi, mask, top = s.table(h)
        c = float(v @ s.X[hi]) / s.nrm[hi]
        d = s.X @ v
        nb = np.argpartition(-d, K)[:K]
        ov = mask[nb].sum() / K
        x = c + .06 * (ov - .3)
        r = int((top > x).sum()) + 1
        return round(min(toPct(r), absPct(c)), 2), round(c, 3), round(float(ov), 2), r
