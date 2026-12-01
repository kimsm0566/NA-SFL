"""Explicit smoke or baseline/proposed training; default main remains20R."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['train','verify'])
    p.add_argument('--output',required=True);p.add_argument('--variant',choices=list('ABCDEFG'),default='E')
    p.add_argument('--seed',type=int,choices=[42,43,44],default=42);p.add_argument('--rounds',type=int,default=20)
    p.add_argument('--smoke',action='store_true');p.add_argument('--settings');p.add_argument('--system-json')
    args=p.parse_args()
    from phase25_selective import runtime
    runtime.configure(args.seed)
    from adaptive_sd.train import frozen,train
    frozen()
    if args.command=='verify':
        from adaptive_sd.verify import verify
        return verify(Path(args.output))
    if args.smoke and args.rounds!=3:raise ValueError('smoke explicitly uses3R to cover budget start; main default20R unchanged')
    if args.rounds<1:raise ValueError('positive round count')
    return train(args)

if __name__=='__main__':main()
