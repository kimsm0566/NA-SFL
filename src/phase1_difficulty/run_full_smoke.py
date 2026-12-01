"""One full native round verifies periodic logging and final partial batches."""
from pathlib import Path
from types import SimpleNamespace
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'source'))
from phase1_difficulty.train import frozen,train
frozen()
train(SimpleNamespace(output=str(ROOT/'smoke_full'),rounds=1,smoke=False))
