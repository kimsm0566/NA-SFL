# FedOptima under the SplitFed-v2 / DT-Rand virtual-time model — assumptions and deviations

Code: `src/fedoptima_vt_20261202/` (events.py = event model, learning.py = GPU callbacks, cost.py = FLOP/byte model, train.py = driver, tests.py = 7 unit tests).
Reference: `src/reference_external/FedOptima` (node/async_client.py, node/async_server_model.py, communication/task_scheduler.py, hsfl/runtime.py config_record, hsfl/model_data.py).

## Shared with SplitFed v2 / DT-Rand (unchanged)
- `inputs/system.json` of `src/results/20261128_nasfl_v2_gpu0` (client_tflops 1.5 x10, server_tflops 20, client/server forward FLOPs per sample, backward_multiplier 2, adam_flops_per_param 14, saved_server_input_gradient_flops_per_sample, propagation_s = 0, client_model_state_bytes, round_links trace slow/medium/fast 10/50/100 Mbps).
- CIFAR-10, Dirichlet 0.1, 10 clients x 3000, seed 42; partition asserted equal to `train_partition.json`. ResNet18 cut 2 split models built by `NASFLTrainer`; initial Client/Server hashes asserted equal to `initial_model_hashes.json['base']`.
- Batches [128]*23+[56] per local epoch. Client epoch *e* uses v2's `_client_batches(round=e, client, local_epoch 0)` shuffle + augmentation seeds (= hsfl adapter `EpochLoader` contract), so epoch 1 is identical to v2 round 1.
- Evaluation: v2 `evaluation.evaluate(coupled=True)` with the FedAsync global Client model + current Server on all 10,000 official Test samples (Full-Server accuracy). Evaluation does not advance virtual time.
- FP32, TF32 off, cuDNN off (`sflv2_fp32`).

## FedOptima algorithm as implemented
- Adam lr 1e-3, weight decay 5e-4 for Client, Aux and Server; optimizers persistent (never reset, also not at FedAsync model loads — as the author's client).
- Aux = `hsfl/model_data.AuxiliaryNetwork` (Conv128->32 3x3 + BN + ReLU + MaxPool2 + Linear 2048->10), initialized from seed('fedoptima_auxiliary_initialization') exactly as `make_models` (unit-tested bitwise). Same initial Aux for all clients.
- Client loop (forever cycling): Client forward -> if it holds the activation credit, enqueue SD (+labels) on its own UL FIFO and consume the credit -> Aux forward/CE/backward through Client -> Aux step, then Client step. Every 24 iterations (`(iter+1) % 24 == 0`, i.e. once per 3000-sample epoch) upload Client+Aux state_dict, block until the FedAsync global returns, load it, continue.
- Server = single worker (TaskScheduler.get_data): queued client models first (FedAsync), else if total buffered SD >= 128 build one 128-sample batch with the counter scheduler (repeatedly the client with the minimum cumulative received-sample counter that has buffered data; ties -> lowest id), Server F/B/Adam with CE (no gradient returned), then `check_activation_counter`: every client whose buffered SD < 128 x act_buffer(=1) gets a credit.
- FedAsync: alpha = 0.9 * s, s = 1 if d <= 4 else 1/(10(d-4)+1), d = global_version - client_version[c]; global = (1-alpha) global + alpha local over Client and Aux; client_version[c] = ++global_version.
- Round = 30,000 completed local sample visits (sum over clients, no barrier). Round *r* ends at the iteration-end event at which cumulative visits first reach 30000·r (overshoot < 128 carries into the next round). Stop after 100 rounds.

## Event model
- Deterministic heap of (time, priority, serial); priorities server_done < tx_end < arrivals(SD/model/credit/global) < forward_end < iteration_end; ties by insertion serial.
- Each client: one iteration at a time; forward segment = n·client_fwd_flops / client_tflops[c]; rest = [n·aux_fwd + 120n (CE) + 2·n·(client_fwd + aux_fwd) + 14·(client_params + aux_params)] / client_tflops[c].
- GPU callbacks run in event order. A client's whole iteration is executed at its start event, with the SD snapshot taken before the step (allowed: nothing else touches that client's model until its next event). Model-upload snapshots are taken at the upload event (after the 24th step).
- Server step (m = 128): [3·m·server_fwd − m·saved_input_gradient + 14·server_params + 120m] / server_tflops (= v2 decoupled formula without v2's +4m monitoring term) = 10.07 ms.
- Independent UL and DL FIFO per client; transfer time = bytes·8 / rate; arrival = end + propagation_s (0). The link rate is `round_links[str(r)][c]` with r = floor(total_visits/30000)+1 evaluated when the transfer actually starts (after queueing); the rate is fixed for the whole transfer. SD upload and model upload share the client's UL FIFO (a model upload can wait behind an in-flight SD upload).

## Deviations / modelling choices (not in the paper/original code, or chosen by us)
1. **Memory-management mechanism** of FedOptima (activation buffer memory control) is not modelled; it affects only server memory, not learning or time in this setting (act_buffer = 1).
2. **Credit message cost** = propagation_s only (0 s, no bytes/serialisation). A credit that arrives while that client's SD upload is still queued/in flight is ignored (hsfl adapter policy); a credit to a client already holding one is a no-op.
3. **Aggregation compute** = 3 FLOPs per floating state element (Client + Aux, 734,826 elements) / server_tflops ≈ 0.11 µs; the Server cannot run a step during it. Model upload/download bytes = Client state 2,709,328 B + Aux state 230,064 B = 2,939,392 B each way.
4. **SD bytes** = m·131072 + 24 + 17m (FP32 SD + v2 wire metadata: int64 labels + int64 IDs + 1 B flag + 24 B header), i.e. the same upload size as SplitFed v2 (the author sends SD + labels only).
5. **Link-rate selection**: global round index from cumulative visits at transfer start; asynchronous clients may be in different local epochs, but all use the same round's trace.
6. **Integer BN buffers** (num_batches_tracked) are FedAsync-averaged and rounded back to int64 (author averages all keys; load_state_dict would truncate).
7. **Epoch-end 'val' messages** of the author's client and the server-side validation/early-stop, LR decay (`lr_decay` flag, only used by the non-FedAsync path) and the 5-h wall-clock stop are not modelled; evaluation is the v2 Full-Server test at round boundaries only.
8. **Server step in progress at a round boundary** is already applied when the round is evaluated (callbacks run at step start; ≤ 10 ms of virtual time).
9. **Client compute** uses the v2 FLOPs/1.5 TFLOPS convention (not the adapter's fixed 0.3/0.6/0.1 s pacing). Aux forward FLOPs from `simulation.profiles.profile_module` on the FedOptima Aux (18,995,210 FLOPs/sample, 57,450 params), same as `hsfl/runtime.profile_auxiliary`.
10. Single seed (42), single run; no repeated measurements.

## Extension run (`extend_vt7524`, user request via coordinator 2026-12-02)
- Fresh deterministic run with the same seeds (continuation from the 100R process is impossible: no simulator/optimizer checkpoint). Rounds 1-100 reproduce the 100R run exactly.
- Stop at the first of: (a) MA5 >= 65% over 5 consecutive per-round evaluations; (b) wall-clock deadline 2026-12-02 06:48 KST (unix 1796161680), checked at round ends; (c) virtual_cumulative_time >= 7,523.54 s (DT-Rand-F25 total). The stopping round is always evaluated. Stop reason/round/virtual time are written to status.json and summary.json; a final inference checkpoint is saved.
- Evaluation every 10 rounds; every round once the latest evaluated accuracy is >= 60%. Rows that were not evaluated have an empty accuracy.
- Beyond round 100 the 100-round link trace is cycled (round r uses trace ((r-1) mod 100)+1).
- A first extension attempt (single eval >= 65% rule) was stopped at round 9 when the rule changed; kept as `extend_vt7524__superseded_stoprule_r9/`.
