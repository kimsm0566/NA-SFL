# Online loss-gradient measurement plan

> 2026-11-30 문서 정리. 역사적 구현 계획: 이 파일은 작성 당시의 계획이며 현재 실행·위임 지시가 아니다. 현재 범위는 [연구 기억](../../11-30/01-project-memory/README.md)을 확인한다.


작성일: 2026-11-07 (Asia/Seoul).

**Goal:** Measure Con versus SD CE and Proto CE during actual rounds2/5/10 at identical Client parameters, before additional lambda tuning.

**Architecture:** Clone175 tested v7 sources, keep canonical166/GPU0 unchanged. Explicit opt-in diagnostic_rounds on existing v7 options. Capture each weighted loss's cut gradient on the actual server forward before its sole optimizer step, then VJP through the retained original Client graph before its ordinary backward. Sum two jobs with native1/group weighting and compare to stored localCon gradient before the Client step. Extra diagnostic gradients use a bounded process-local keyed mailbox, with CUDA event/record_stream ownership; normal SD/gradient/model TCP payloads remain unchanged.

**User scope:** Round2/5/10 classification gradient relationships; actual weighted norms and cosine; no assertion that same direction proves better generalization. Ruling: fresh10round early-start2 runs at existing lambda.1 and.5, beta.1/tau.1, original Proto+SD10/W2/DualBN/pacing/±10%/seed42. These two existing values are comparison cases, not a new hyperparameter search. No100round or GPU0 work. Each measured round120groups, each run360groups, both720groups. Full10x3000 samples/round.

**Constraints:** hsfl-keepalive only, all model workGPU1UUID; no CPU models/GPU regression suite/packages. Final1/global latest5 policy and raw results preserved. Extra VJPs can affect liveFCFS timing/order; this is accuracy/gradient diagnosis and not a TTA comparison or exact replay of past trajectories.

## Tasks

- [x] Add RED no-model opt-in/config/mailbox tests; implement observer/hooks only in isolated copy.
- [x] Run model-free relevant tests; numerical runtime guards compare loss component sum with actual server-returned Client gradient and prove no extra .grad/parameter mutation. Review graph lifetime, dualBN, event and allocator ownership, parameter/group/version identities, partial56 and actual1/2 mean.
- [x] Freeze new source/config maps; launch two fresh10round GPU1 runs sequentially; failure stops later case; actual native completion/gradient/bytes/source/drain audits and perround Fast/Slow/Client/layer summary+plots.
- [x] Verify first Round2 actual measurement and document live status, then report completed results when available. No extra training after requested scope.

## Ledger

- 151 pure-control/transport checks passed, independent observer and manager review no blockers.177source frozen/175prior+166canonical unchanged. GPU1allocation passed.
- 15:09KST supervisor441072/child441079 startedlambda.1 then.5 sequentialfresh10R. Diagnostic models are verified/discarded through native temporary path to preserve prior20R models/registry. No100R.
- 15:14KST actuallambda.1Round2 measured120groups/30kvisits; Client and cut decompositionerrors6.99e-7/5.32e-8, nativeversion/norm match, Server240..479 complete. Con–SDCE mean+.2213/negative10.83%/weightedratio2.823%; Con–ProtoCE+.1427/23.33%/12.926%. Remainingtargetrounds/case stillrunning. Completion/audit/report handleddurably bysupervisor; thisledgerisnot a completedstudyclaim.
- 15:48KST both10round conditions completed.15:49 raw720groups/native114artifact/177source perrun/current166/prior175 reverified and supervisor exited/GPU1idle confirmed. FullCSV/JSON/PNG/PDF and completion_verification written. Finalaccuracyλ.1/.5=44.48/35.80; strongλ'sSDcoshigher yetaccuracy lower; R10Con/weightedProtoCE201.79% but Con/wholeCE24.80%. EarlierMSE–Conweaknegative λ.5 differs fromfixed20snapshot; no group with MSE opposing over10% ofCon. No further training after authorizedscope.
