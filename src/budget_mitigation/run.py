"""Explicit fresh100R Phase A/B entry; same official full-model Test evaluation."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True)
    p.add_argument('--variant',choices=['B0','B1','B2','MAX','CAP15','CAP10'],required=True)
    p.add_argument('--seed',type=int,choices=[42],default=42);p.add_argument('--rounds',type=int,default=100)
    p.add_argument('--smoke',action='store_true');p.add_argument('--settings',required=True);p.add_argument('--system-json',required=True)
    args=p.parse_args()
    if args.rounds!=(3 if args.smoke else 100):raise ValueError('smoke3R/main100R only')
    from phase25_selective import runtime
    runtime.configure(args.seed)
    from adaptive_sd.train import frozen,train
    frozen();train(args)
if __name__=='__main__':main()
