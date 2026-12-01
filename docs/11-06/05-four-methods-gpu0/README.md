# GPU0 네 방법 재학습 — FLOPs/FLOPS + 변동 링크

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


2026-11-06 사용자가 Client10명·GPU0에서 SplitFedV2, NA-SFLv6, FedOptima, PiPAR를 다시 비교하도록 지시했다. 후속 지시에 따라 **새 FLOPs/FLOPS 연산 조건과 ±10% 네트워크**를 사용하며, 이번 v6 조건은 **프로토타입을 모두 제거하고 SD 비율1.0**으로 설정했다.

## 현재 상태

후속 확인: SplitFedV2의 실제2roundSmoke/원시count·byte·집계를 통과했고, 현재 v6 SD100% Smoke가 GPU0의 childPID336256에서 실행 중이다. 원본manifest198개·checkpointregistry·동결source166개의 불변과 v6의q1/Proto계수전부0을 다시 확인했다. 네 방법100round 본학습은 아직 시작하지 않았고 자동 큐에 등록돼 있다. [첫Smoke 완료 감사 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1049).

**21:20 KST GPU0 실제 실행 시작.** Supervisor PID335285가 SplitFedV2의 실제2round Smoke부터 시작했다. 이어서 v6 SD100%, FedOptima, PiPAR의 실제Smoke를 확인하고, 모두 통과하면 같은 순서로 fresh100round 본학습을 실행한다. **큐 등록/Smoke 시작은 네 방법의100round 완료를 뜻하지 않는다.**

- [실시간 상태 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1050)
- [Supervisor 로그 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1051)
- [현재 SplitFedV2 로그 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1052)
- [실행 명령·PID — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1053)
- [검토·동결 소스166개 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1054)

GPU0는 RTX A5000 UUID`GPU-7d535c37-129f-638e-71e0-06eeae4751f5`만 노출한다. 최초 실제 CUDA 연산과 약7.0GiB 사용을 확인했으며 GPU1은 사용하지 않는다. GPU0가 다른 compute process에 점유되면 다음 조건은 시작하지 않는다. 새 컨테이너·전역 패키지 설치·GPU 회귀 suite는 없다.

## 공통 조건

| 항목 | 설정 |
| --- | --- |
| 모델·데이터 | 기존 CIFAR-stem ResNet18 / cut2 / CIFAR10 |
| Client·분할 | 10명×3,000개, Dirichletα.1, 기존 disjoint IDs, seed42 |
| 배치 | B128, 마지막 B56, drop_last=False |
| Optimizer | Adam.001, wd.0005, betas.9/.999, eps1e-8 |
| Precision | FP32, TF32 off |
| Client compute | Client ID별 Uniform[1,2] TFLOPS, seed42 전용 추첨 |
| Server compute | 전체 Server 자원20 TFLOPS, replica마다20을 배정하지 않음 |
| FLOPs | 실제 ResNet18 구조의 meta/FX profile; MAC2; BW=2×F 추정; Adam14ops/parameter |
| Fast8명 링크 | UL/DL100/100Mbps, 각각 round별독립±10% |
| Slow0·5 링크 | UL20/DL50Mbps, 각각독립±10%, RTT10ms |
| 통신 | 실제 Mininet 독립 TCP 링크, 모델 FedAvg 전송도 같은 링크 |
| 본학습 | fresh100round; FedOptima는30,000 완료 local visits를1round로 정의 |

기존0.3/0.6초 padding은 모두0으로 두고 **FLOPs/FLOPS에서 계산한 목표 시간의 남은 부분만** 기다린다. 물리 GPU/host 연산이 목표보다 오래 걸리면 짧게 만들 수 없으므로 actual wall/CUDA, target, padding, overrun을 구분해 남긴다. 이는 독립 장치의 정확한20TFLOPS 실측 재현이나 가상시간만으로 산출한 결과가 아니다.

[Resolved 설정 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1055) · [100round 네트워크 속도표 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1056)

## 네 방법의 학습 차이

| 방법 | Client 학습 | Server | Round당 update |
| --- | --- | --- | --- |
| SplitFedV2 | 전원 전체SD/Server gradient, 배치마다Step | persistent shared Server, Job별Step | Client240 / Server240 |
| v6 SD100% | 전원 전체SD, 두 whole-batch Forward·각gradient1/2누적 뒤Step | bare SFLV2Server, CE1, Job별Step | Client120 / Server240 |
| FedOptima | 원래 Aux local gradient와 async model aggregation | 원래 counter scheduler/shared Server | 실제 local/server counts 기록, 고정 같다고 가정하지 않음 |
| PiPAR fixed2 | B128→64×2/B56→28×2 microbatch pipeline, Client 한Step | Client별 Server replica, micro CE/2누적 뒤한Step; 전체 자원은직렬화 | Client240 / Server240, microJobs480 |

이번 `v6 SD100%`의 실제 method는 `na_sfl_pipeline_sd_only`다. Proto 생성/전송/Server Proto forward/BN 통계/MSE/Global bank/Aux가 없다. **원본 v6의 Proto+SD10% 구조와 결과를 덮어쓰지 않고 별도 ablation**으로 보존한다. W2의 grouping과 누적 업데이트는 유지한다.

PiPAR는 [저자의 공식 PipeLearn](https://github.com/blessonvar/PipeLearn) commit`a53421ec62e1617dc9a5af54a9c1ee907004d1ff`에서 Client.train_split, ServerReplica.train_split, split_batch, get_average_model 정의를 AST로 그대로 컴파일해 사용한다. 파일26개의 Git blob SHA1·SHA256을 확인했다. 양쪽 모델을 epoch 경계에서 평균하고 Adam state는 저자 동작처럼 유지한다. **cut2/depth2를 고정한 환경 적응 조건**이며 자동 cut/depth 최적화의 완전 재현은 아니다. [논문](https://arxiv.org/abs/2302.12803) · [원본 보존 대장 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1057)

FedOptima는 기존 adapter의 GPU1·5h/rolling70 기본값을 유지하고, 이번 명시적 settings에만 GPU0·fixed100visit-round·FLOPs를 적용한다. Aux 실제 구조의 Forward는18,995,210FLOPs/sample·57,450params이며 Client/Aux Adam을 각각 한 번 계산한다. 비동기 모델 집계/SD 업로드credit1/원래 counter 스케줄러는 유지한다. 네트워크 rate는 global30k visit 경계에서 open TCP에 적용하므로 barrier 방법의 drained 경계와 적용 시점 의미가 다르다.

## 시간·계측 기준

- 각 엔진의 원시 elapsed는 그대로 보존한다. 비교 그래프/CSV는 **초기 모델 전송부터 학습·round별 공식 Test까지**, native만 수행하는 최초 Test의 정확한 측정 시간을 빼서 기준을 맞춘다. 빼는 값과 raw/normalized elapsed를 함께 저장한다.
- native의 Client idle은 padded F/B/Adam interval union 기준, Server service idle과 CUDA model idle은 별도 계산한다. 이는 물리 GPU utilization이 아니다.
- FedOptima의 비동기 Client에는 존재하지 않는 round barrier idle을 만들지 않는다. 실제 compute_events/통신 기록을 보존하며 없는 집계값은 채우지 않는다.
- PiPAR는 20개의 실제 CUDA stream을 한 번 만들고 모든 round에서 재사용한다. 각 phase/round의 실제 stream ID와 round별 peak를 기록한다.
- Worker 중단은 owned child에 cooperative interrupt를 보내 기존 actor/TCP/Mininet finally 정리를 실행하고, parent가 종료를 기다린다. 다른 GPU나 다른 프로세스를 종료하지 않는다.

## 검증과 보존

- 최종 CPU **668개 통과**, 기존 dependency deprecation warning14개. [로그 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1058)
- no-Proto/fullSD·W2/partial/odd/CE-gradient·실제 CPU socketpair·shared Server target·author gradient 및 양쪽 평균·stream 재사용·fixed100/async Smoke·GPU 점유 guard·시간 normalization·owned-child 정리를 확인했다. 실제 CUDA/Mininet 동작은 현재 시작한2roundSmoke가 확인한다.
- 독립 검토의 시간 기준/child 정리/idle GPU process guard P2를 수정해 재검토했고 남은P1/P2는 없었다.
- 실행 전 기존 source132개 중 예상10개 변경만 확인했다. 이전 manifest198개와 당시 최종5모델·registry hash는 보존했다. [시작 전 감사 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1059)
- 실제 학습 중 Python/YAML 소스166개는 동결한다. 기존의 원시 결과/config/snapshot은 변경하지 않는다. Smoke checkpoint는 자체 검증 후 삭제하며, 본학습 완료 모델은 기존 **실험당 최종1개·전체 최신5개** 정책을 따른다.

## 명령·자동 출력

현재 실행 명령은 컨테이너 `/workspace/HSFL/src`에서 다음과 같다. 같은 경로의 재실행은 거절되므로 필요할 때 새 run02를 지정한다. 현재 실행을 중복으로 시작하지 않는다.

```bash
CUDA_VISIBLE_DEVICES=GPU-7d535c37-129f-638e-71e0-06eeae4751f5 \
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
python -u run_exp_main.py four-methods --rounds 100 \
  --result-path results/20261106_four_methods_gpu0/run01
```

`run01/smoke/<method>/`, `run01/main/<method>/`에 각 engine의 원시 결과를 보존한다. Supervisor는 `worker_results/`, `smoke_passed.json`, live`status.json`, 완료한 방법별 `comparison.json/csv`, round/실제시간별 `accuracy_comparison.png/pdf`를 자동 생성한다. 아직 생성되지 않은 완료 파일을 완료 근거로 사용하지 않는다. 코드·결과는 이번 요청으로 GitHub에 게시하지 않았다.

주요 변경: `utils/na_sfl_compute.py`, `na_sfl_batch.py`, `four_methods_experiment.py`, `pipar_runtime.py`, `pipar_control.py`; 기존 NA config/pipeline/trainer/actor/run/parser의 opt-in 확장과 FedOptima hsfl runtime/control 설정 확장; 단일 `run_exp_main.py four-methods` dispatch. [구현 계획](PLAN.md)
