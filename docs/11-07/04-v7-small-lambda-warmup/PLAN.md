# Small lambda and delayed contrastive implementation plan

> 2026-11-30 문서 정리. 역사적 구현 계획: 이 파일은 작성 당시의 계획이며 현재 실행·위임 지시가 아니다. 현재 범위는 [연구 기억](../../11-30/01-project-memory/README.md)을 확인한다.


작성일: 2026-11-07 (Asia/Seoul).

**Goal:** Execute the user-specified λ=.05/.1/.5 sweep and follow it with Local Contrastive starting after10completed rounds. Keep β=.1/τ=.1 and original v6 learning/Mininet settings.

**Architecture:** Clone the completed174-source v7 tree. Add optional `local_contrastive.start_round`, default2 with unchanged old normalized configs. Gate actual local gradient computation and Anchor DL at the same predicate. Global Prototype accumulation, MSE, Server Loss/Adam and two-batch Client updates run continuously during warmup. Run an independent GPU1 supervisor; canonical166 and historical174 trees remain unchanged.

**Spec:** Latest user instruction in chat: test.05/.1/.5 then add Contrastive after10rounds. Model/data/network/learning details remain those of docs/11-07/02-v7-probe-gpu1/README.md.

## Constraints and decisions

- All code executes in hsfl-keepalive; numerical training only on GPU1 UUID GPU-029a0a4c-92bf-adf8-8c9f-2b082a20dd50. GPU0 current four-method experiment is preserved.
- No MSE ablation, scheduling/in-flight changes,100round or new packages. Normal final1/global latest5 checkpoint policy.
- Warmup means rounds1..10 have no Local loss/gradient nor Anchor DL. Round11 uses the frozen Global Prototype from round10. Server count aggregation/MSE remain active in warmup.
- User explicitly selected equal20round comparisons including baseline. Seven fresh20round runs: early .05/.1/.5, delayed .05/.1/.5, v6baseline0. Report R10 separately; delayed applies R11..20. The exact order is recorded in settings.json.
- No extra CPU model computation or GPU regression suite. Pure configuration/scheduling/serialization checks only; real training audits establish the on/off boundary.

## Review focus

Inclusive start boundary at11; no accidental warmup parameter update or Anchor traffic; identical previous-round/version and two-graph cleanup; fresh seed/data/rate prefixes and comparable total rounds; failure blocks all later training.

## Tasks

- [x] 1. Preserve source174 and clone; add failing no-model tests for default2, explicit11, invalid round and pre-start no-CUDA/no-transfer behavior.
- [x] 2. Add gate/config and Client/Trainer integration. Run new checks and previous model-free v7/control/transport reports; keep legacy normalized configs unchanged.
- [x] 3. Freeze new source/config and implement durable sequential early/delayed experiment with raw10round and final summaries, loss/gradient/accuracy/time curves, source/network/model audits and failure cleanup.
- [x] 4. Review, preflight GPU1, launch, verify first actual progress, and document exact commands/status. No claim of completed study at launch.

## Ledger

- Preserved original174-source tree and existing experiment results; fresh copy in src/results/20261107_v7_small_lambda_warmup_gpu1/launch_source/.

- Gate checks: 15 new cases (RED9 failures before implementation, GREEN50 cases), expanded pure-control/transport/report checks138 passed. No model CPU computation.

- Seven normalized configs share all other settings, source175 frozen, independent runtime/supervisor review found no blocking issue, manager8 pure checks passed. GPU1 CUDA allocation passed and native GPU1 run started02:39KST, supervisor366316/firstchild366323. First native round completed (30kvisits/Client120/Server240/Anchor0), actual GPU1 and frozen snapshot175 confirmed. All7 completion is a later durable supervisor outcome.
