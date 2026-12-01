"""Independent Phase1 CLI, run only from a frozen experiment source copy."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from phase1_difficulty.train import frozen,train

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['verify','train'])
    p.add_argument('--output',required=True)
    p.add_argument('--rounds',type=int,default=20)
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args();frozen()
    if args.command=='verify':
        from phase1_difficulty.validate import verify
        return verify(Path(args.output))
    if not args.smoke and args.rounds!=20:raise ValueError('Phase1 main is exactly20R; no100R')
    return train(args)

if __name__=='__main__':main()
