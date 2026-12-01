"""One explicit seed per fresh process, shared by all stochastic components."""
import hashlib

SEED = 42

def configure(value):
    global SEED
    if value not in (42, 43, 44):
        raise ValueError('Only the three predeclared Phase 2.5 seeds are allowed')
    SEED = int(value)

def seed(*parts):
    return int.from_bytes(hashlib.sha256(':'.join(map(str, (SEED, *parts))).encode()).digest()[:8], 'little') % (2**63 - 1)
