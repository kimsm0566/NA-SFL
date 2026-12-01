"""Exact partial budget; top entropy followed by sampling its complement."""
import hashlib
import math
import numpy as np
from phase25_selective import runtime

MODES = ('full', 'random', 'entropy', 'mix80', 'mix50')
FRACTIONS = dict(full=None, random=0., entropy=1., mix80=.8, mix50=.5)

def budgets(mode, n, round_id):
    if mode not in MODES or type(n) is not int or n < 1 or type(round_id) is not int or round_id < 1:
        raise ValueError('Invalid policy, batch size or round')
    if mode == 'full' or round_id == 1:
        return n, n, 0
    m = math.ceil(.2 * n)
    # Decimal round-half-up, represented exactly by integer arithmetic.
    numerator = dict(random=0, entropy=100, mix80=80, mix50=50)[mode]
    top = (numerator * m + 50) // 100
    return m, top, m - top

def indices(mode, round_id, job_id, ce, entropy):
    ce, entropy = np.asarray(ce), np.asarray(entropy)
    if ce.ndim != 1 or not len(ce) or entropy.shape != ce.shape or not np.isfinite(ce).all() or not np.isfinite(entropy).all():
        raise ValueError('Finite one-dimensional pre-step score arrays required')
    n = len(ce)
    m, top, random_n = budgets(mode, n, round_id)
    if m == n:
        return np.arange(n, dtype=np.int64)
    rank = np.argsort(-entropy, kind='stable')
    chosen = rank[:top]
    if random_n:
        # Preserve the old Random seed42 stream exactly. Mixing gets its own
        # stream and never consumes a training/augmentation/global RNG.
        namespace = 'phase2_sampling' if mode == 'random' else 'phase25_' + mode
        key = ':'.join(map(str, (runtime.SEED, namespace, *job_id))).encode()
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], 'little'))
        remaining = np.setdiff1d(np.arange(n), chosen, assume_unique=True)
        chosen = np.concatenate((chosen, rng.choice(remaining, random_n, replace=False)))
    assert len(chosen) == len(np.unique(chosen)) == m
    return np.sort(chosen).astype(np.int64)
