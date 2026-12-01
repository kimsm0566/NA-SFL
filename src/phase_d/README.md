# Phase D budget ablation

2026-11-19. Four policies x three seeds42/43/44 x fresh20R; C OFF, Mix80 unchanged.
D0 global fixed.5; D1 client fixed.5; D2 client dynamic Otsu; D3 client R1 reference Otsu.
R1/R2 full; R3+ previous-round-only budgets, original EMA.3/rho.2/min.2/max1/delta.1/recoveryON.
Fixed256bin[0,1] Otsu, lowest-center tie; nearconstant/one-bin/no-split fallback.5,
NaN/Inf invalid. Threshold is for budget only, not a selection cutoff.
Actual CUDA0 learning + unchanged online virtual system (Client1.5/Server20TFLOPS).
Preserve original independent per-direction UL/DL20R trace shared by all12runs.
Controller/Otsu CPU overhead not assigned artificial virtual costs.

Prepare fresh via keepalive Docker `python -m phase_d.prepare`, then start frozen
`source/phase_d/launch.py` detached. No implicit resume or checkpoints. All controls,
D0-vs-old CUDA gradient/model/Adam and fixed/arbitrary-rate gradient gates,
each-seed matched3R smokes, full raw/time/entropy audits precede main runs.
D0 seed42 smoke+main must exactly reproduce original D full saved metrics/jobs/logits.
After12runs aggregate mean/sampleSD, TTA reached counts, entropy histograms and
standard4 perrun plus diagnostics; no automatic followup experiment.
