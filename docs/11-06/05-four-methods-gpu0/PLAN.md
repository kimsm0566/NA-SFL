# Four methods on GPU0 under FLOPs/FLOPS timing Implementation Plan

> 2026-11-30 문서 정리. 역사적 구현 계획: 이 파일은 작성 당시의 계획이며 현재 실행·위임 지시가 아니다. 현재 범위는 [연구 기억](../../11-30/01-project-memory/README.md)을 확인한다.


> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans. Track steps with checkboxes.

**Goal:** Fresh GPU0-only learning comparison of SplitFedV2, v6 SD-only100%, FedOptima, and fixed-cut/depth PiPAR under shared FLOPs/FLOPS capabilities and ±10% Mininet links.

**Architecture:** Keep existing NA and author learning engines. Add opt-in FLOPs targets and explicit GPU0 experiment settings, a no-Proto full-SD pipeline mode, and a PiPAR environment adapter. Launch sequential actual2round Smoke then fresh100round, freezing all source before any training. Never use GPU1. Use the existing single project entrypoint for the comparison supervisor/worker commands.

**Tech Stack:** Existing keepalive Docker, PyTorch2.4.0 CUDA, independent Client streams/threads, Mininet TCP; existing meta FLOPs calculator, author FedOptima and PiPAR source.

**Spec:** User request2026-11-06:10 Clients/GPU0/four methods; new FLOPs/FLOPS and ±10% links; remove all Proto from v6 and use SD ratio1.0. Existing ResNet18/cut2/CIFAR10/10×3000/Dirichlet.1/seed42/B128+56/Adam.001/wd.0005 retained by default. Each100round is our stated comparison default; FedOptima30k completed local visits define a round.

## Constraints and review focus

- Client compute U[1,2]TFLOPS stateless seed42, Server20TFLOPS. BW2×Forward, Adam14 scalar ops/parameter. Reuse structural profile. Delay only remaining target time; log physical GPU time and target overruns. No double old0.3/0.6 pacing, no simulated claims for measured wall time.
- GPU0 UUID7d535c37-129f-638e-71e0-06eeae4751f5 only; no new containers/packages, no GPU regression suite. GPU1 untouched. Fresh seeds/initial models/partition/rate traces match across methods.
- v6 full-SD is a separate ablation, never overwrite original Proto+SD10% v6 or results. W2/one Client Step per2 whole batches; bare SFLV2 Server/CE1, no Proto forward/BN/bank/MSE.
- PiPAR is fixed cut2/depth2 microbatch pipeline: B128→2×64, B56→2×28, both models accumulate then1Step/group. Author source/provenance must be recorded; fixed tuning is distinct from automatic-cut optimum. Preserve both halves' aggregation semantics.
- FedOptima original local Aux/async aggregation/counter scheduler retained. Parameterize GPU and100visit-round stop without changing old default GPU1/5h/rolling70 policy. Profile its actual Aux for timing.
- Common Server20TFLOPS is a total resource, never multiply by concurrent replica count. Serialize/pad Server work consistently and record targets/actuals/overrun.
- Smoke2round verifies actual CUDA/TCP bytes/steps/visits/partial/drain/finite/no-Proto/gpu/source; smoke checkpoint discarded, old checkpoints preserved. Main save uses existing final1/latest5 policy. No pending GPU run may see source mutation.

## Shared interfaces (root-owned)

`utils.na_sfl_compute` will provide:
- `build_compute_config(model_id='resnet18_cifar', seed=42, n_clients=10, server_tflops=20., backward_multiplier=2., adam_flops_per_param=14.) -> dict`: immutable-by-convention JSON timing model with perClient `client_tflops` list and profile scalars.
- `client_target(compute, client_id, phase, samples, *, optimizer_steps=0, auxiliary_forward_flops_per_sample=0., auxiliary_params=0) -> float`: phase `forward`/`backward`/`auxiliary`; backward includes2×Client F and optionalClient Adam. Auxiliary means(1+BW)×AuxF + AuxAdam, not Client backward.
- `server_target(compute, samples, *, optimizer_steps=1) -> float`: (1+BW)×ServerF×samples + Adam×ServerParams×steps dividedServerTFLOPS. No Proto for this comparison.
- Existing `pace_phase(started,target,aborted)` returns target/elapsed/padding/overrun; use it with synchronized own streams. No module/device-global synchronize across Client streams.
- Resolved NA config gains `compute_model` (None by default) with zero old phase values. `phase_targets(config,samples,mode,client_id=0)` uses this whenpresent. New opt-in generated config is provided by comparison worker.

## Task A — NA SD-only pipeline (independent agent)

Files owned: `utils/na_sfl_pipeline.py`, `utils/na_sfl_config.py`, `utils/na_sfl_train.py`, `utils/deit_async.py`, `utils/na_sfl_run.py`, `utils/option.py`; new tests/config specific to this mode. Root doesnot edit these concurrently.
- [ ] TDD a new method `na_sfl_pipeline_sd_only` with full SD ratio1 and all Proto fields zero; original C unchanged.
- [ ] Reuse existing W2 engine and bare SFLV2Server, update pipeline method predicates/checkpoints/artifacts as necessary without classifying it as Proto.
- [ ] Integrate common Client targets with clientID and correct one-Adam/group, Server targets after real compute before gradient is made available. Log target/padding/overrun, CUDA and wall independently.
- [ ] Tests original compatibility + noProto + counts/mean graph update + partial/odd + FLOPs target calls. No GPU execution by agent; root launches actualSmoke after integration.

## Task B — FedOptima settings (independent agent)

Owned `reference_external/FedOptima/hsfl/{runtime,control}.py`, optional new tests; original author files unchanged.
- [ ] TDD optional settings argument: GPU UUID0, compute_model, max_rounds100. Defaults preserve prior adapter semantics.
- [ ] Profile canonical Aux on meta and apply per-phase FLOPs pacing without oldfixed padding; one shared Server targets. Record target/actual/padding/overrun.
- [ ] Stop after100 evaluations of30k completed visits (no early rolling70 whenfixed100 mode). Actual2roundSmoke retainsallClient partial/drain gates. Root owns invocation/plotting/completion audits.

## Task C — PiPAR adapter (independent agent)

Owned new `utils/pipar_runtime.py`, `utils/pipar_control.py` ifneeded, PiPAR-specific tests; author PipeLearn source under`reference_external/PipeLearn` mustremain byte-identical.
- [ ] Read original official PipeLearn Client/ServerReplica split loops and implement/adapt fixedcut2/depth2 environment path reusingauthorlearning logic. Keep partial batches, loss/microbatch weighting, step counts, bothhalves aggregation.
- [ ] Common model/data loader/Mininet framing and single totalServer resource; GPU0-only; all payloads CPU-frozen forasyncsender.
- [ ] Public `run(result_path, *, settings, smoke=False) -> dict`. settings contains`compute_model`, `gpu_uuid`, `rounds=100`, network. CPUtests/actualrootSmoke and artifactsource/bytes/drain/checkpoint policy.

## Root tasks — timing, integration, execution

- [ ] RootTDD shared compute profile/targets, configfile generation, deterministic traces and physical overrun accounting.
- [ ] Build single-entrypoint supervisor/worker forfour methods, exactinitial/data/network/compute identity, preservation, sequentialGPU0Smoke→freshmain, finalcomparison CSV/plots/status andcheckpointrules.
- [ ] FullCPU suite and fresh independent review; actualGPU0Smoke eachmethod, no oldGPUregression suite. Freeze/hashes all sources beforeSmoke/main.
- [ ] Start sequential100round queue only afterallfourvalidpreflight/Smoke; recordlivePID/status/log and eventualcompletion. Preserveoldresults; documentdifferences includingPiPARmicrobatchvsNAwholebatchgroup andFedOptimaasyncvisitround.

## Decisions

- User explicitly chosenewcomputeandv6noProto/fullSD; noadditionalpermissionrequestneeded. ExistingResNet18/data/optimizer/seedretained;100roundcommoncapstated incommentary.
- NoGit repository/worktreeexists; isolate newmodules and captureoriginalsource/results/checkpoints beforeedits.
- Current officialPiPAR public tree SHA`a53421ec62e1617dc9a5af54a9c1ee907004d1ff` is verified viaGitHubconnector. Official repository https://github.com/blessonvar/PipeLearn; paper https://arxiv.org/abs/2302.12803. Capturecommit beforedownloading.
