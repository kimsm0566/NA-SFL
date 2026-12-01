"""Log the existing strict admission check's exact queries; decision unchanged."""
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'source'))
import phase2_selective.train as training
native=training.admit
def traced_admit():
    trace=[];original=subprocess.check_output;status='failed'
    def query(*args,**kwargs):
        value=original(*args,**kwargs)
        if args and args[0][0]=='nvidia-smi':trace.append(dict(command=args[0],output=value,utc=datetime.now(timezone.utc).isoformat()))
        return value
    subprocess.check_output=query
    try:
        result=native();status='passed';return result
    finally:
        subprocess.check_output=original
        (ROOT/'child_admission.json').write_text(json.dumps(dict(status=status,criteria='Original child admission, unchanged: UUID/no processes/0% utilization/80% free',queries=trace),indent=2,sort_keys=True)+'\n')
training.admit=traced_admit
from phase2_selective.run_exp_main import main
if __name__=='__main__':main()
