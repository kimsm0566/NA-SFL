# FedOptima VGG5 / patience30 Implementation Plan

> 2026-11-30 문서 정리. 역사적 구현 계획: 이 파일은 작성 당시의 계획이며 현재 실행·위임 지시가 아니다. 현재 범위는 [연구 기억](../../11-30/01-project-memory/README.md)을 확인한다.


> **For agentic workers:** Use superpowers:executing-plans to implement task-by-task. The user's explicit implementation request authorizes this defined change; no additional approval gate.

**Goal:** A runnable isolated source using the published VGG5 graph/initialization and 30-evaluation patience.
**Architecture:** Preserve canonical/frozen sources. Adapt the existing full/client/server interfaces in a copied source, share the model definition with FLOPs profiling, regenerate fresh config templates.
**Tech Stack:** Existing PyTorch2.4 container, meta tests and pure Python termination checks.
**Spec:** README.md.

## Global Constraints

No active/canonical Python/YAML edits, no original results/checkpoint overwrite, no main training, no CPU model Forward/Backward. Preserve cut2, Adam.001,100×500/B128, data/network seed42 and36000s. Latest user answer disables rolling10>75 termination; keep that mean as a metric only. Existing results retain their prior model identity.

## Review Focus

- Reference graph: Pool only after Conv1/2; no FC ReLU; Xavier initialization and bias0.
- Full/split keys and parameters must agree; older model checkpoints must not silently load.
- Actual and simulated FLOPs agree and old profile is rejected; non-VGG models unchanged.
- Patience counts official evaluations: ties bad; strict best resets; 29 bad does not stop,30 does. Ten-hour budget remains active with accuracy-target termination disabled.
- New entry/config paths must not import old source or write old outputs, and FedOptima must use the same full/client/server model as other methods.

## Task 1: isolated source and model parity

- [x] Copy frozen source; preserve input hashes and original model/source reference.
- [x] Add failing meta/reference graph tests and patience30 default boundary tests; run RED.
- [x] Update `source/models/model.py` VGG5 graph/Xavier init and reuse it in `source/simulation/models.py`.
- [x] Update expected parameter counts and resolve new FLOPs profiles; test actual/profile metadata equality.

## Task 2: execution settings and verification

- [x] Set new-source `Patience` default30 and prepare explicit30 configs/settings for v6/SplitFedV2/FedOptima; disable75% target and retain10h budget.
- [x] Verify fresh output paths, model signatures, independent reference parity, stop replay and affected regression tests.
- [x] If idle device is available, one targeted GPU reference output/gradient/state comparison; otherwise record why not run.
- [x] Fresh review of patch scope, address important findings, verify source hashes, document runnable commands and limitations. Final130 control/meta tests and exact CUDA model parity pass; no new training.
