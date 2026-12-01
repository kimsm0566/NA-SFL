"""Copy and narrowly adapt frozen Phase2; never edit the earlier packages."""
from pathlib import Path

SRC = Path('/workspace/HSFL/src')
OLD = SRC / 'results/20261115_phase2_selective_sd/recovery_01/source/phase2_selective'
NEW = SRC / 'phase25_selective'

def main():
    for name in ('client.py', 'train.py', 'metrics.py', 'verify.py'):
        path = NEW / name
        if path.exists():
            raise RuntimeError('Fresh adaptation only: ' + name)
        text = (OLD / name).read_text().replace('phase2_selective', 'phase25_selective')
        text = text.replace('Phase2', 'Phase2.5')
        if name == 'client.py':
            text = text.replace('ResidualAux,seed,cpu_scores', 'ResidualAux,cpu_scores')
            text = text.replace('from phase25_selective.selection import indices', 'from phase25_selective.selection import indices\nfrom phase25_selective.runtime import seed')
        elif name == 'metrics.py':
            text = text.replace('import numpy as np', 'import numpy as np\nfrom phase25_selective import runtime')
            text = text.replace('seed=42', 'seed=runtime.SEED')
        elif name == 'train.py':
            text = text.replace('from phase25_selective.selection import MODES', 'from phase25_selective.selection import MODES\nfrom phase25_selective import runtime\nfrom phase25_selective.admission import admit')
            text = text.replace('    cfg[\'phase2\']=', '    cfg[\'seed\']=runtime.SEED\n    cfg[\'phase2\']=')
            text = text.replace('3000,.1,42)', '3000,.1,runtime.SEED)').replace("'dirichlet',.1,42)", "'dirichlet',.1,runtime.SEED)")
            text = text.replace('seed=42', 'seed=runtime.SEED')
            text = text.replace('    admission=admit()', "    admission=admit(Path(args.output).parent/(Path(args.output).name+'_admission.json'))")
        elif name == 'verify.py':
            text = text.replace("('random','entropy','local_ce')", "('random','entropy','mix80','mix50')").replace("'local_ce'", "'mix80'")
            text = text.replace('3000,.1,42)', '3000,.1,runtime.SEED)')
            text = text.replace('from copy import deepcopy', 'from copy import deepcopy\nfrom phase25_selective import runtime')
            # Phase1 Bank is fixed seed42; its equivalence gate belongs to42.
            # Separate seed43/44 native smokes verify those full runs.
        path.write_text(text)
    print('Adapted four frozen files; original Phase2 unchanged')

if __name__ == '__main__':
    main()
