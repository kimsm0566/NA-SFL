# HASFL (arXiv 2506.08426) on the SplitFed-v2 / DT-Rand virtual-time axis — assumptions and deviations

Code: `src/hasfl_vt_20261202/` — `config.py` settings, `cost.py` per-cut FLOP/byte profile + latency Eqs.(28)-(39),
`algo.py` Algorithm 2 (BCD: Prop.1 BS + Dinkelbach MS), `learning.py` training/forging/estimation/evaluation,
`train.py` Algorithm 1 driver, `tests.py` 5 unit tests (Dinkelbach = brute force, Newton root = closed form,
cut-2 costs = v2, split/resplit preserves the function).
Paper equations were taken from the arXiv HTML (v1); Eqs.(48)-(50), (54)-(56) (Dinkelbach/MILP details) are not in it.

## Shared with SplitFed v2 / DT-Rand / FedOptima (unchanged)
- `inputs/system.json` of `src/results/20261128_nasfl_v2_gpu0`: client 1.5 TFLOPS x10, server 20 TFLOPS, backward = 2x forward,
  Adam 14 FLOPs/param, CE 120 FLOPs/sample, propagation 0, `round_links` trace (slow/med/fast ~10/50/100 Mbps, clients 0-2 / 3-6 / 7-9).
- CIFAR-10, Dirichlet 0.1, 10 clients x 3000, seed 42 (partition asserted equal to v2 `train_partition.json`);
  ResNet18-CIFAR from `models/model.py`, initial weights = v2 (cut-2 Client/Server digests asserted equal to `initial_model_hashes.json`).
- FP32, TF32 off, cuDNN off (`sflv2_fp32`).
- Link trace index advances every 30,000 completed sample visits (same rule as FedOptima), cycled after trace round 100.
- Stop at virtual time 7,523.538623849436 s (DT-Rand-F25 budget). TTA65 = virtual time of the first evaluation with
  server accuracy >= 65 %. Unlike the FedOptima extension (which stops at 65 %), HASFL keeps running to the budget
  (coordinator instruction); TTA65 is recorded at its first crossing.

## Paper values used
- gamma = 5e-4 (as Adam lr), I = 15 (Table I). Everything in Table I about hardware/links/N is replaced by the v2 values above.

## Cut candidates and "layers"
- Cuts mu_i in {1,2,3} = after ResNet18 stage layer1 / layer2 (= v2 cut 2) / layer3 (the only boundaries `models/model.py` supports;
  whole BasicBlock stages). Layer units j for the bound: U0 = stem+layer1, U1 = layer2, U2 = layer3, U3 = layer4+fc.
  Gt[c] = sum_{j<c} G_j^2 is the drift term for L_c = c; sum_j sigma_j^2 runs over all 4 units (Theorem 1).
- Per-cut quantities profiled on meta tensors with the same counter as v2 (`simulation.profiles.profile_module`):
  client fwd FLOPs/sample 308.3M / 578.1M / 847.2M; server fwd 807.7M / 537.9M / 268.8M; activation 262,144 / 131,072 / 65,536 B/sample;
  client state 601,896 / 2,709,328 / 11,118,456 B; client params 149,824 / 675,392 / 2,775,104.

## Latency model (Eqs.28-39 with v2 conventions)
- T_i^F = b·ρ_c/f_i; T_i^B = (2·b·ρ_c + 14·client_params_c)/f_i (v2 coupled-client formula incl. Adam).
- Upload = (b·(act_c + 17) + 24)·8 / r^U (v2 wire: FP32 SD + int64 label + int64 ID + 1 B flag + 24 B header);
  gradient download = (b·(act_c + 8) + 24)·8 / r^D (v2 coupled response).
- Server = Σ_i b_i·(3·ρ^s_c + 120)/f_s + 14·(|h_s| + Σ_i |h_{m,i}|)/f_s (Eqs.30-31 + Adam; server computes the input gradient).
- T_S = max_i(T^F + T^U) + T_server + max_i(T^D + T^B) (Eq.38). T_A = max_i δ_{c_i}/r_i^U + max_i δ_{c_i}/r_i^D (Eq.39) with
  device↔fed-server rates = device↔server rates (r_{i,f} = r_i) and **Λ_s/r_sf = Λ_s/r_fs = 0: the fed server is co-located with the
  main server** (v2 has a single server). At an aggregation round the upload uses the old cuts, the download the new cuts.
- Rates are those of the round in which the transfer happens (round-constant). Time spent on estimation/optimisation, the probe
  minibatches, and evaluation does not advance the virtual clock (as FedOptima: evaluation is free).

## Training (Algorithm 1, Eqs.2-7)
- Representation: each client i holds a ClientModel(L_c) = [w_{c,i}; h_{m,i}] (device part up to its cut c_i, server non-common part up to
  L_c = max_i c_i); one common ServerModel(L_c) = h_s. Running device part and h_{m,i} in one module is numerically identical to sending the
  smashed data (FP32, no compression).
- Per round each client draws b_i samples from its own stream (per-client reshuffle every 3000-sample epoch, seed sha256(42:hasfl_shuffle:i:e);
  a batch may span an epoch boundary). Augmentation RandomCrop(32,pad 4, zero) + HFlip + Normalize = v2 `build_loader`, but implemented
  on-device with a per-(round, client) generator (statistically identical, not bit-identical to v2's PIL pipeline).
- h_s update (Eq.4 / Alg.1 line 13): gradients of the N clients averaged (1/N Σ_i ∇F_i), **one Adam step** on h_s. Identical to Eq.4's
  parameter averaging for SGD; for Adam it is the natural single-optimizer equivalent (per-copy Adam states are not kept).
  BN running statistics of h_s: every client's forward starts from h_s^{t-1}'s buffers and the N resulting buffers are averaged (exact Eq.4).
- h_{m,i}, w_{c,i}: own per-client Adam (Eqs.5-6). Optimizer: **Adam, lr 5e-4 (=gamma), weight decay 5e-4, betas (0.9,0.999)** —
  the paper does not state the optimizer; weight decay as in v2/FedOptima. Optimizer states persist across aggregation (as FedOptima).
- Every I = 15 rounds: forge h_{c,i} = [w_{c,i}; h_{m,i}], uniform average (Eq.7), redistribute. Then (Alg.1 line 24) Algorithm 2 re-decides
  (b, mu); if L_c changes, client/server parts are re-cut from the forged global model; Adam moments move with their parameters
  (h_s→h_{m,i}: copied; h_{m,i}→h_s: averaged over clients, step = max).
- Other rounds (Alg.1 line 29): only the BS sub-problem (Prop.1) with the estimates/epsilon of the last Algorithm 2 call and the link rates of
  the next round. Initial (b^0, mu^0) = Algorithm 2 on the initial model at tau = 0 (no aggregation at 0).

## Estimation of beta, sigma_j^2, G_j^2 ("following [24]" = Wang et al., JSAC 2019; method not given in HASFL)
- At every Algorithm 2 call, on the forged global model w (train-mode BN, separate probe RNG, does not touch the training streams):
  per client two independent augmented minibatches of 32 → per-unit gradients g1, g2.
  sigma_j^2 = mean_i 32·||g1_j − g2_j||²/2 (per-sample variance), G_j^2 = mean_i (||g1_j||² + ||g2_j||²)/2.
- beta = mean_i ||∇F_i(w_i) − ∇F_i(w)|| / ||w_i − w|| on the same probe batch, w_i = client i's own forged model [h_{c,i}; h_s] just before
  averaging ([24]'s local-vs-global estimator). At tau = 0 there are no local models: w_i = w − gamma·∇F_i(w) (one probe SGD step).

## Objective, epsilon, solvers (Algorithm 2)
- Θ = (T_S + T_A/I) / (ε − βγ Σ_i Σ_j σ_j²/b_i / N² − 4β²γ²I²·Gt[L_c]) (Eq.43, constant 2ϑ/γ dropped — argmin unchanged).
- **ε rule (ours; the paper gives no value):** ε = 2 × (variance term at b_i = 1 ∀i + drift term at L_c = 3), recomputed at each
  Algorithm 2 call — the smallest round number that keeps the denominator positive for every feasible (b, mu), doubled.
  Sensitivity on the tau=0 estimates: ε = 1.01×/2×/(feasibility at b=64)… all give mu = cut 1 for all clients and b ∈ [1,5]; the drift term
  (β ≈ 5e2 measured) dominates the variance term, so the bound always prefers the shallowest L_c and small batches.
- C4 (memory) unknown → b_i ≤ 64 (paper's RBS upper bound). κ_i = min(64, (T_3 − header)/slope, (T_4 − const)/slope) for the affine v2 times.
- P1 (Prop.1): T fixed at the current (b, mu); Newton-Jacobi (projected on b ≥ 1) on Eq.52 multiplied by b_i² (per-coordinate quadratic,
  Newton from the right of its vertex); one-time rounding over {1, ⌊b̂⌋, ⌈b̂⌉, ⌊κ⌋} ∩ [1, ⌊κ⌋], coordinate-wise in client order with Θ'(b).
- P2 (Eq.57): Dinkelbach; the parametric inner problem min N(mu) − λD(mu) (the paper's MILP) is solved exactly by enumerating all
  3^10 cut vectors (no MILP solver in the container); the result is asserted equal to the direct argmin of N/D.
- BCD until |ΔΘ| ≤ 1e-9·Θ (max 100). Initial point not given in the paper → multi-start: current (b, mu) plus uniform b ∈ {1,8,32,64}
  × cut ∈ {1,2,3}; the lowest Θ wins. All candidate runs are logged in `decisions.jsonl`.

## Evaluation and outputs
- At every aggregation (every 15 rounds) and at the end: Full-Server accuracy of the forged global [h_c; h_s] on all 10,000 official
  Test samples (eval-mode BN, Normalize only). Same metric as FedOptima/v2 `server_only_accuracy` (own loop: no per-sample npz dumps).
  If the budget ends between aggregations, the final row evaluates an evaluation-only forge (not applied to training).
- `round_metrics.csv` (one row per evaluation: round, virtual_cumulative_time, server_only_accuracy, b_per_client, cut_per_client, Lc, ...),
  `hasfl_rounds.csv` (every round: virtual time components, next b/cuts), `decisions.jsonl` (every Algorithm 2 call with estimates,
  ε, BCD log, multi-start), `summary.json` (final/best accuracy, TTA65), `config.json`.
- Single seed (42), single run.
