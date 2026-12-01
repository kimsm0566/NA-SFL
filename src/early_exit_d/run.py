import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', required=True)
    p.add_argument('--variant', choices=['A0','A1','A2'], required=True)
    p.add_argument('--rounds', type=int, required=True)
    p.add_argument('--seed', type=int, choices=[42], default=42)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--settings', required=True)
    p.add_argument('--system-json', required=True)
    args = p.parse_args()
    assert args.rounds == (3 if args.smoke else 100)
    from phase25_selective import runtime
    runtime.configure(args.seed)
    from adaptive_sd.train import frozen, train
    frozen()
    train(args)


if __name__ == '__main__': main()
