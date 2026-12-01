from pathlib import Path
import argparse
import os
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--architecture',required=True,choices=['MLP128','Linear'])
    p.add_argument('--output',required=True);p.add_argument('--rounds',required=True,type=int)
    p.add_argument('--smoke',action='store_true');p.add_argument('--settings',required=True)
    p.add_argument('--system-json',required=True)
    args=p.parse_args();assert args.rounds==(3 if args.smoke else 100)
    os.environ['HSFL_AUX_ARCH']=args.architecture
    args.variant='A2';args.seed=42
    from phase25_selective import runtime
    runtime.configure(42)
    from adaptive_sd.train import frozen,train
    frozen();train(args)


if __name__=='__main__':main()
