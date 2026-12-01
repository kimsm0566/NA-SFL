"""Frozen-only CLI: verification or fresh Phase2 training; never implicit resume."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from phase2_selective.train import frozen,train
from phase2_selective.selection import MODES

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['verify','train']);p.add_argument('--output',required=True)
    p.add_argument('--mode',choices=MODES,default='full');p.add_argument('--rounds',type=int,default=20);p.add_argument('--smoke',action='store_true')
    args=p.parse_args();frozen()
    if args.command=='verify':
        from phase2_selective.verify import verify
        return verify(Path(args.output))
    if (not args.smoke and args.rounds!=20) or (args.smoke and args.rounds!=2):raise ValueError('Phase2 is exactly20R, or explicitly2R smoke; no100R')
    return train(args)

if __name__=='__main__':main()
