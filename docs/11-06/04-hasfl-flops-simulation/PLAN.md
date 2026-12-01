# HASFL FLOPs/FLOPS Timing Simulation Implementation Plan

> 2026-11-30 문서 정리. 역사적 구현 계획: 이 파일은 작성 당시의 계획이며 현재 실행·위임 지시가 아니다. 현재 범위는 [연구 기억](../../11-30/01-project-memory/README.md)을 확인한다.


> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Preserve NA-SFL training/results and implement reproducible CPU timing-only v5/v6 FCFS simulation for four split models and 10–50 virtual Clients.

**Architecture:** Add `src/simulation/` for model/profile, pure event engine, deterministic workload/compute/network traces, and reporting. Add only an explicit `simulate` dispatch to the existing entrypoint; the training path and its models/configs remain unchanged. Independent model/profile and engine tasks use separate files and tests; integration/reporting is owned by the root agent.

**Tech Stack:** Existing PyTorch2.4.0 CPU/meta tensors, NumPy, heapq, pytest, PyYAML, Matplotlib. No new package/image/container/GPU work.

**Spec:** [User attachment](spec.txt), attached HASFL arXiv2506.08426v1 PDF preserved in `src/results/20261106_hasfl_flops_simulation/`.

## Global Constraints

- Existing v1–v6 training semantics, frozen results/configs/manifests/checkpoints and network traces are preserved. No actual learning, accuracy, TTA or physical-device latency claims.
- Client1–2TFLOPS uniform/default; Server20TFLOPS; 5/10TFLOPS are our sensitivity assumptions. Time=FLOPs/FLOPS; 1MAC=2FLOPs; backward ratios1.5/2/3 are explicit approximations. No existing pacing/delay/spec-ratio conversion.
- Models: exact specified VGG5/VGG9, CIFAR ResNet20 split after complete block5, existing CIFAR ResNet18 cut2 reused. B1/56/128 shapes/bytes and parameter sums checked.
- FCFS full-payload receipt, one Server Job at a time, one UL Sender/DL resource per Client, independent links, no Concat. v6 group2 Forward versions fixed, scaled gradients1/group_size, one Client step; odd singleton supported.
- Separate capacity_stress virtual label workload and dataset_fixed real CIFAR labels/unique IDs. Trace RNG is stateless and independent across workload/compute/network; paired algorithms use identical inputs.
- Artifacts use `results/YYYYMMDD_description/`; persistent tests are reusable, short checks inline. No Git repository exists; record original source hashes and a copy of the entrypoint rather than fabricate commits/worktrees.

## Review Focus

- Same-time arrivals/completions: deterministic ordering, no phantom queue length or serialized independent UL links.
- Sender frees on last-bit transmission; propagation until full receipt is separate, so the next UL may overlap propagation but not serialization.
- Odd groups, partial batches, zero-duration synthetic phases: drain and update counts remain correct.
- v6 idle/UL/gradient intervals overlap; union/difference partition must not double-count useful work or round-end wait.
- Fast sends SD+labels only; its Prototype is constructed on Server. Slow sends actual classes/counts plus sampled SD and receives both gradients/identity tensors; do not assume10 classes or double Adam.

## Task 1 — Split models and structural FLOPs (independent)

**Files:** `src/simulation/models.py`, `src/simulation/profiles.py`, `src/tests/test_na_sfl_sim_models_cpu.py`.

**Interfaces:**
- `build_split_models(model_id, device='meta') -> (full, client, server, layout)`; IDs `vgg5`, `vgg9`, `resnet20_cifar`, `resnet18_cifar`.
- `profile_model(model_id, batch_sizes=(1,56,128)) -> dict`: `model_id`, `cut_layer`, `total_params`, `client_params`, `server_params`, `boundary_shape`, `client_forward_flops_per_sample`, `server_forward_flops_per_sample`, `batches`(list of shape/byte/FLOPs rows), documented FLOPs convention/unsupported operations.
- `job_cost(profile, samples, classes, client_type, *, backward_multiplier=2.0, adam_flops_per_param=14.0, sample_ratio=0.1) -> dict`: FLOPs fields `client_forward_flops`, `client_backward_flops`, `client_optimizer_flops`, `server_forward_flops`, `server_backward_flops`, `server_optimizer_flops`, `server_job_flops`; `upload_bytes`, `download_bytes`, `selected_sd_count`, `prototype_count`, `details`.
- Cost includes Client whole-batch Forward/backward, Slow local Prototype preparation, both Server model branches and one Server Adam. Adam14 operations/parameter is explicit approximation. Structural module/FX shape counting uses meta tensors, includes residual adds or explicitly inventories unsupported ops.
- Payload tensor dtypes match actual protocol: Fast UL SDfloat32+B int64 labels, DL SDfloat32 gradient. Slow UL Protofloat32+C int64 classes+C int64 counts+K SDfloat32+K int64 labels+K int32 indices; DL Proto/SDfloat32 gradients+C int64 classes+K int32 indices. K uses existing nearest-integer half-up `sample_count`, not ceil. JSON/TCP headers excluded and labelled.

- [x] Write independent literals for VGG shapes/2MiB/4MiB/ResNet shapes16MiB, parameter split, tiny Conv/Linear MAC counting and unknown-op handling; run RED.
- [x] Implement models and profiler; Server BN structure supports existing Dual BN wrapper without separate learned affine weights. Check all3 batch sizes via actual meta forward shapes.
- [x] Test varying class counts/partial sample counts/one-Adam and exact protocol tensor byte formulas; run GREEN.

## Task 2 — Event engine and metrics (independent)

**Files:** `src/simulation/engine.py`, `src/tests/test_na_sfl_sim_engine_cpu.py`.

**Interfaces:**
- Frozen `JobSpec(client_id, batch_id, samples, proto_count, client_type, forward_s, backward_s, optimizer_s, server_s, upload_bytes, download_bytes, uplink_mbps, downlink_mbps, propagation_s=0.005)`.
- `simulate_round(job_specs, algorithm, round_id=1) -> dict` with `jobs`, `clients`, `metrics`, `queue_segments`.
- `algorithm` is `v5` or `v6`. Each Client batch IDs contiguous0..B−1; input validation rejects bad durations/rates/duplicates.
- Job logs: spec's Forward/UL/queue/Server/DL/BW/optimizer timestamps, group_id, group_size, versions, gradient_scale, actual step owner. Serialization completion and full-receipt timestamps separately recorded.
- Metrics: counts/updates/bytes, train=max Client optimizer complete, Server busy/idle, queue max/area/empty/0-or1/wait stats, per-Client phase busy/idle/upload-wait/gradient-wait/round-end, max in-flight, overlap. No accuracy/TTA.
- Same-time events are explicitly prioritized; process all arrived jobs before FCFS service dispatch. Active service is excluded from queue. DL transmission never blocks Server compute. v6 second F happens before any group B, independent UL continues.

- [x] Write hand-derived one/two-Client timelines, busy/idle/queue areas, FCFS ties, serialized UL vs independent Clients, v6 F2/UL1 overlap and no B before F2; run RED.
- [x] Implement heap event state machines and interval metrics; drain all resources; group mean metadata and odd singleton.
- [x] Verify N10×24=240/120 steps, N50×24=1200/600, deterministic repeat, bounded in-flight, partial/zero-duration cases; run GREEN.

## Task 3 — Configuration, paired workload/trace and costs (root)

**Files:** `src/simulation/scenario.py`, `src/simulation/__init__.py`, `src/configs/na_sfl_simulation.yaml`, `src/tests/test_na_sfl_sim_scenario_cpu.py`.

- [x] Write RED tests for reproducible prefix compute/network traces and N10 network values identical to existing rate generator, 80:20 classes independent of compute, actual batch class cardinality, capacity/fixed separation and partial totals.
- [x] Implement strict YAML validation and independent keyed RNG. Defaults N10/20/30/40/50, four models, v5/v6, Server5/10/20, three simulated rounds, homogeneous1/1.5/2 or uniform1–2, BW ratio default2 configurable1.5/2/3.
- [x] Implement virtual capacity labels from per-Client Dirichlet alpha.1; dataset_fixed uses local CIFAR10 labels and existing disjoint balanced allocator (deterministic remainder allocation). Default stress24 full B128; optional last_batch_size56 reproduces old workload. Record3072 virtual visits/Client rather than mislabel3000.
- [x] Generate JobSpec from profile costs divided by assumed TFLOPS; record all paired seed/trace/config hashes, selected classes and counts. Network tensor bytes + one-way RTT/2; each direction resource independent; no TCP congestion/header/packet/retransmission model.
- [x] Run GREEN; confirm no CUDA/model-training/Mininet dependency in engine/scenario.

## Task 4 — Single CLI and artifacts (root)

**Files:** `src/simulation/cli.py`, `src/simulation/artifacts.py`, minimal `src/run_exp_main.py` dispatch, `src/tests/test_na_sfl_sim_cli_cpu.py`.

- [x] RED: `python run_exp_main.py simulate --help`, config/overrides, smoke output schema, reject overwrite and timing-only accuracy/TTA fields; existing training parser unchanged.
- [x] `simulate --config configs/na_sfl_simulation.yaml` dispatches lazily before training path; `--smoke-test` uses B small event workload then full base matrix is a separate explicit command. Support model/count/Server/Client/BW/round/last-batch/dataset-fixed overrides.
- [x] CSV/JSON profiles, job events, Client/round/system metrics and paired trace tables. Eight required plot topics, assumed capability/timing-only/HASFL-style captions, representative arrival/service/queue timeline. Separate capacity/fixed outputs and measured wall vs simulated time.
- [x] Preserve existing entrypoint byte copy; verify all original training Python/YAML except dispatch are unchanged and all retained checkpoints unchanged.

## Task 5 — Verification, smoke, matrix and report

- [x] Baseline CPU suite then all new reusable unit tests and full CPU suite with CUDA hidden; no GPU suite.
- [x] Fresh independent read-only whole-change review and resolve findings with regression tests.
- [x] Smoke four model shape/profile and N10 v5/v6 event drain; default capacity matrix4models×2algorithms×5counts×3Server capacities×3rounds. Run dataset_fixed check and focused compute/BW sensitivity, not full combinatorial product.
- [x] Verify deterministic rerun selected cases, all FCFS/resource/group/byte/busy-idle/queue integral invariants; preserve source/config/input/output hashes.
- [x] Write Korean report with model table, sensitivity/queue bottleneck interpretation, commands, changed files, test results, modelling limitations. Update current source README/AGENTS only after verification.

## Decisions / ledger

- User's direct request authorizes implementing and executing the attached timing-only specification; no actual learning is authorized or needed.
- Fast Proto is generated on Server as in existing v5/v6. Sending a second Proto payload from Fast would change the actual algorithm.
- Default capacity stress uses24 complete B128 batches (3072 virtual samples/Client); B56 is explicitly configurable and dataset_fixed naturally produces partial batches. This removes ambiguity rather than silently reporting153600 visits as150000.
- The HASFL paper's20TFLOPS/[1,2]TFLOPS assumptions and Eq.(28)/(31) are the compute source. Existing wireless rates and v5/v6 FCFS are our scenario; not a complete HASFL reproduction or Jetson measurement.
- No Git worktree can exist without a Git repository. New simulation files are isolated by package; original byte/hash snapshot and existing final5 are preserved.

## Completion ledger — 2026-11-06

- Baseline505 → final590 CPU tests; no GPU suite/training/Mininet/packages.
- Root/scoped RED→GREEN evidence and final full suite are stored in the result bundle.
- Independent whole-change review found inconsistent aggregate ratio weighting. Added two failing regressions, fixed wall-time denominators/max wait, rejected dataset-fixed smoke before output creation, and completed re-review with no remaining P2.
- Initial timing artifacts were retained in `initial_verification/`; final scenarios rerun after the fix. Default120cases/360simulated rounds; all final scenarios272cases/512rounds/356800Jobs. Selected3rounds recomputed; raw FCFS/resource/cost/bytes/group/idle/queue/hash audit passed.
- Ruling: add focused60/80 Client extension for VGG9/ResNet18 at5/20TFLOPS — proves optional input support and distinguishes burst queues from near-saturation; one round only, not physical GPU capacity.
- Existing sources120/121, all179 old manifests and final5 checkpoint bytes/registry preserved; entrypoint dispatch is the sole intended original-source edit. Documents and resolved configs/snapshots identify all modelling exclusions.
