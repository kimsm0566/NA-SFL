# NA-SFLv7 Implementation Plan

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다. 역사적 구현 계획: 이 파일은 작성 당시의 계획이며 현재 실행·위임 지시가 아니다. 현재 범위는 [연구 기억](../../11-30/01-project-memory/README.md)을 확인한다.


작성일: 2026-11-07 (Asia/Seoul).

> Execute inline with writing-plans, test-driven-development and verification-before-completion. The user's attached implementation specification authorizes implementation; no further design approval is required.

**Goal:** Add previous-round Global Prototype guided local contrastive learning to original v6 (Prototype + Random SD10%, W2/accum2), with a diagnostic-only gradient probe.

**Architecture:** Extend the current pipeline in an isolated source copy. Keep the original PipelineClient and PrototypeServer loss/optimizer implementation; a v7 Client subclass computes local parameter gradients after both payloads are queued, retains the original graphs, then combines local gradients with the existing group-mean server gradients immediately before the sole Client Adam step. Reuse count-weighted server memory and actual Mininet tensor framing for compact anchors.

**Spec:** [User specification — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1060).

**Global constraints:** Active canonical source166 files and running experiments remain unchanged. GPU0 is occupied by the four-method experiment; GPU1 remains unused. All Python runs inside hsfl-keepalive. No CPU model computation or GPU regression suite. This request implements v7 while existing experiments run; it does not launch v7 Probe, short convergence or100round experiments.

**Design choices:** A new opt-in method `na_sfl_v7_contrastive`; no change to original methods. Default mode=probe, temperature=.1, lambda=null. Training requires an explicit nonnegative lambda. Preserve original v6 compute pacing/network settings for the first v7 study; no migration to the ongoing full-SD FLOPs comparison. Beta0 is allowed only as an explicit later ablation. Anchors carry class/count/version metadata and traverse actual DL links at the start of r>=2, with timing/bytes included in elapsed wall. Absent/zero-norm anchors are invalid; samples without a positive are excluded. Loss averages over valid samples. R1 skips. Group averages by actual group size, including singleton groups. Probe never adds local gradients. No automatic lambda choice before real probes and short trials exist.

**Review focus:** same parameter version and graph lifetime; early responses preserved during local work; no hidden extra Forward/Adam/BN updates; round/version and invalid-anchor handling; honest separation of host overlap, aligned CUDA overlap, timing overhead and unmeasured counterfactual delay.

## Tasks

- [x] 1. Preserve166-source baseline and establish isolated tree; pure config/lifecycle tests RED→GREEN. No Git repository exists, so SHA256 maps replace commits/worktrees.
- [x] 2. Implement compact detached FP32 anchor packet validation and full-batch proxy loss; write CUDA-only numerical/gradient tests (execution deferred until GPU0 available).
- [x] 3. Implement v7 PipelineClient local autograd.grad before responses are consumed; retain graph, parameter-space probe norms/cosine, one final combined step, explicit cleanup. Add CUDA tests comparing analytical reference updates and probe equivalence.
- [x] 4. Integrate method/config, actual DL anchor delivery, pipeline callback order, metrics/checkpoint compatibility, report outputs and CLI. Control tests use real group/Future behavior without models.
- [x] 5. Implement CPU-only probe statistics/lambda candidates and short-trial selection report, commands/configs for fresh5roundProbe,10round candidates and100round runs. Reject incomplete measurements and never auto-start training.
- [x] 6. Run syntax/import/config/control checks in the copy with CUDA hidden, collect CUDA tests without running, review changes, audit active166-source hashes and experiment progress, record pending GPU checks and exact run commands.

## Validation ledger

- Baseline166 files copied with matching hashes to `src/results/20261107_na_sfl_v7_preparation/working_source/`.
- Ruling: numerical tests are CUDA-only and are deferred while authorized GPU0 is busy; pure control/schema tests may run now. No GPU1 or CPU model substitute.
- Ruling: attached100round/probe instructions describe the staged v7 workflow; the user's current request is implementation alongside the existing experiments. No new training is launched or queued automatically.
- Task1/4/5: config, scheduling, actual socket framing and generated-config gates verified by failures before implementation and passing checks afterward. Probe includes explicit immutable previous-round versions and unchanged v6 server loss.
- Task2/3:29 CUDA numerical cases authored/collected; no CUDA numerical execution or CPU model substitute. This is a recorded validation gap, not a passing numerical test claim.
- Final review: independent read-only reviewer found no remaining P1/P2 after fixes. Early-response tail overcount, selected temperature depending on input order and incomplete Probe provenance gates reproduced then fixed. Sender-queue pending overlap also fixed via RED→GREEN.
- Final: model-free checks119 passing; known14 Matplotlib/PyParsing warnings; AST160/import8/config2; canonical166 source hashes unchanged. Actual smoke/probe/candidate/main/ablation all not run.
- Ruling: keep implementation in the reviewed source copy during active training. Its results symlink targets the existing common project registry, so future copied-source training follows the existing final1/global-latest5 policy. Canonical promotion is not needed to use this copy after GPU0 becomes free.
