"""Explicit D-only fresh run; keep real CUDA training and online virtual FCFS."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['train','verify']);p.add_argument('--output',required=True)
    p.add_argument('--variant',choices=['D0','D1','D2','D3'],default='D0');p.add_argument('--seed',type=int,choices=[42,43,44],default=42)
    p.add_argument('--rounds',type=int,default=20);p.add_argument('--smoke',action='store_true');p.add_argument('--settings');p.add_argument('--system-json')
    args=p.parse_args();from phase25_selective import runtime;runtime.configure(args.seed)
    from adaptive_sd.train import frozen,train
    frozen()
    if args.command=='verify':
        from phase_d.verify import verify
        return verify(Path(args.output))
    if not args.system_json or args.rounds!=(3 if args.smoke else 20):raise ValueError('explicit virtual system; smoke3R/main20R')
    return train(args)
if __name__=='__main__':main()
