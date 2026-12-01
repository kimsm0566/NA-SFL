"""Frozen-only entrypoint for Phase2.5 CUDA gates and fresh20R runs."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phase25_selective import runtime

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['verify', 'train'])
    p.add_argument('--output', required=True)
    p.add_argument('--mode', choices=['full', 'random', 'entropy', 'mix80', 'mix50'], default='full')
    p.add_argument('--seed', type=int, choices=[42, 43, 44], default=42)
    p.add_argument('--rounds', type=int, default=20)
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    runtime.configure(args.seed)
    from phase25_selective.train import frozen, train
    frozen()
    if args.command == 'verify':
        if args.seed != 42:
            raise ValueError('Phase1 equality gate uses seed42; other seeds have native smoke gates')
        from phase25_selective.verify import verify
        return verify(Path(args.output))
    if args.rounds != (2 if args.smoke else 20):
        raise ValueError('Only fresh20R or explicit2R smoke allowed')
    return train(args)

if __name__ == '__main__':
    main()
