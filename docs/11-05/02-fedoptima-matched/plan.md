# FedOptima Matched Environment Implementation Plan

> 2026-11-30 문서 정리. 역사적 구현 계획: 이 파일은 작성 당시의 계획이며 현재 실행·위임 지시가 아니다. 현재 범위는 [연구 기억](../../11-30/01-project-memory/README.md)을 확인한다.


> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Independent adapter modules use the dispatching-parallel-agents skill; integration is owned by the primary agent.

**Goal:** Run FedOptima on GPU1 with the existing HSFL model/data/network and stop at rolling10mean>70 or training wall>=18000s.

**Architecture:** Opt-in adapter in the original FedOptima run.py. Reuse original learning/scheduler/communication classes; isolate model/data, streaming Mininet, stopping control and runtime adapters.

**Tech Stack:** Existing PyTorch2.4/CUDA12.1, Mininet/LinuxBridge/TCLink, TCP pickle protocol, Python threading.

**Spec:** [Approved requirements and implementation rulings](README.md).

## Global Constraints

All code execution uses existing hsfl-keepalive. GPU1 only for actual training; no GPU regression suite. Active NA behavior and old results remain unchanged. All new code under src; preserve raw outputs/frozen source. No fixed100round cap. Latest10 excludes initial and must be strictly>70. Final checkpoint1/project latest5.

## Review Focus

1. Exact70 versus strictlygreater and fewer than10 evaluations; invalid accuracy or timeout without incoming jobs.
2. Partial56, disjoint existing partition IDs, exact CIFAR cut2 architecture/initial state, no data or global package downloads.
3. No socket in host namespace and no double shaping; readback all20rates; own-resource cleanup on exception.
4. Cross-thread exception propagation, bounded scheduler/receiver shutdown, no silent CPU fallback or unbounded activation queue.
5. Stop cannot report success before models/metrics/source/network/final retention are audited; timeout partial model is labeled.

### Task 1: Model/data adapter

- [x] Add `src/reference_external/FedOptima/hsfl/model_data.py` and CPU metadata tests.
- [x] Return original-compatible models with identical NA Client/Server key order, CIFAR-stem cut2 and128-channel Aux. Deterministic original partitions/augmentation; B128/partial56; no forward/backward CPU test.
- [ ] Interface: `make_models(seed=42, cut=2)` returns mapping complete/client/server/auxiliary_net; `make_loaders(seed=42, data_path=..., batch_size=128)` returns10 training loaders,testloader,metadata. Loader exposes current batch size/epoch via adapter callback or metadata, documented to integrator.

### Task 2: Live Mininet adapter

- [x] Add `hsfl/network.py` and mock CPU tests. Subclass existing MininetNetwork; original NA network code unchanged.
- [ ] Interface: `StreamingNetwork(config,result_dir)` context; `apply_live_round(round_id)` rate readback record; inherited `create_connections()` connects10 pairs. Preserve owned sockets while ratechanging, keyed existing rate values. No topology/realnetwork execution by worker agent.

### Task 3: Stop/accounting policy

- [x] Add `hsfl/control.py` and CPU tests first (RED→GREEN).
- [ ] Interface: `ExperimentControl(max_wall_s=18000, window=10, threshold=70, samples_per_round=30000, clock=time.monotonic)`; `start()`, `record_visits(client_id,samples)`, `evaluation_due()`, `record_evaluation(correct,total,**metadata)`, `poll_stop()`, `request_stop(reason)`, `snapshot()`; safe across threads, event exposed as `.stop_event`.
- [x] Store exact last10mean Decimal text; correctcount based; no stop before10; exact70doesnotstop; >=18000stops even without batches; roundrows sequential andactual visits separate.

### Task 4: Integrate original runtime

- [x] Add `hsfl/runtime.py`, original `run.py --hsfl-experiment` opt-in; tests for scheduler cancellation, immutable outgoing snapshots and finite statistics.
- [x] Adapt original classes rather than reimplement FedOptima learning. Enforce GPU1, phasepacing, cancel propagation, ownstream synchronization and actual TCP traffic. Evaluate on30kvisits and apply links without global barrier.
- [x] Bundle final model and existing retention. Freeze source/config and write manifest/status/raw metrics. Supervisor records failure and cleans topology on all paths.

### Task 5: Verify and launch

- [x] Run focused CPU tests and independent source review; fix material issues before GPU run.
- [x] Short actual Mininet/GPU1 training, boundedtime, complete at least1evaluation and allpartial56; noGPUregressionsuite. Verify/discard only its own checkpoint.
- [x] Freeze final sources; start fresh main run detached with rolling10/5h stop, confirm realupdates/GPU1/links/status. Document launch and completion audit automation.

## Progress

2026-11-05: User approved model/network adaptation and replaced fixed training budget with rolling10mean>70 /5h. Ruling: no extra approval needed; preserve author async optimization and expose comparison limits. Workspace root is not a Git repository; original external repository is nested and has only local dependency untracked content. Changes are opt-in there; no whole-project worktree can be created.


00:43 KST: CPU379passed/18.56s, independent review and credit/grant scoped re-review passed. smoke01 failure/source preserved; smoke02 completed2eval/63712visits/Server210updates/all10partial2times/finite own checkpoint discarded/network closed/byte equality/source hashes. Fresh main PID248566 and supervisor248385 running since00:39; launch audit verified76frozen source files and priorNA57 unchanged,7completed evaluations/Server793updates at audit time. Remaining work is ongoing training and the supervisor automatic completion audit; no completion/convergence claim.
