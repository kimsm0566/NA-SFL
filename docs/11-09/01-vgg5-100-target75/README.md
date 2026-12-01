# VGG5·100 Client 세 방법: 최근10 평균75%·방법별 최대10시간

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


**11월10일 결과 확인: 본학습은 실패했다.** v6가21R 완료 후22R에서OOM으로 중단됐고, SplitFedV2/FedOptima 본학습은 시작되지 않았다. 마지막53.41%/최근10평균49.776%,R21평가까지799.762초다. [실패 원인·부분 결과·표준 네 그림](../../11-10/01-vgg5-100-partial-results/README.md)을 우선한다. 아래 시작 기록과 실행 절차는 당시 이력이다.

사용자 지시로 GPU0에서 **NA-SFLv6 → SplitFedV2 → FedOptima**를 순차 실행한다. 각 방법을 새 초기값에서 시작하며, **공식 Test 정확도 최근10개 평균이 엄격히75%보다 높거나, 각 방법의 학습 clock이36,000초에 도달하면 종료**한다. 정확히75%이거나 평가가10회 미만이면 정확도 조건으로 종료하지 않는다. 100round 고정 종료와 plateau 종료는 없다. GPU1은 사용하지 않는다.

현재 실제 진행·완료 여부는 [status.json — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1302)을 따른다. 준비·검증 실행과 본학습 완료를 구분한다. 실험 묶음은 [결과 경로 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1303)다. 코드·관리 입력을 동결했고 기존 canonical184파일 및 기존7개 checkpoint/registry를 보존한다.

**11월9일00:45 KST 본학습 시작 확인(이력):** 세 실제 Smoke가 모두 정상 종료했고 원시 산출물 v6 56개/SplitFedV2 32개/FedOptima122개의 SHA를 재확인했다. 초기 Client/Server·분할·데이터 hash가 세 방법에서 일치했다. GPU0 idle 재확인 후 부모661411/첫 v6 child661419로 fresh 본학습을 시작했으며 실제 GPU0 CUDA process를 확인했다. 이후 오류로 종료했으며 세 방법 완료가 아니다. [Smoke 완료 감사 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1304)와 [Smoke 네 그림씩 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1305)을 참고한다.

## 공통 설정

| 항목 | 값 |
| --- | --- |
| Model / Dataset | 프로젝트 VGG5 cut2 / CIFAR-10 |
| 데이터 | 100명×500장, 총50,000장 disjoint, Dirichletα.1 |
| Batch / Seed | 128,128,128,116 / 42 |
| Optimizer | Adam0.001, weight decay0.0005 |
| 자원 | GPU0 RTX A5000 한 장, Client별 thread/stream 및 공유 Server |
| 연산 pacing | 기존 FLOPs/FLOPS, Client1~2 / Server20 TFLOPS; 실제 실행시간이 하한 |
| 네트워크 | 실제 Mininet 독립100link, Fast80 / Slow20(ID0,5,…,95) |
| UL/DL / RTT | Fast100/100, Slow20/50Mbps / 10ms |
| 변동 | Client별 UL/DL 독립 ±10%, keyed seed42, round/관측 단위 |

| 방법 | 고유 동작 | 공식 평가 단위 |
| --- | --- | --- |
| NA-SFLv6 | 원래 Hybrid: Fast fullSD, Slow Prototype+randomSD10%, DualBN/MSE 유지, W2 두 배치 평균/ClientStep1회 | 동기 full50,000장 round |
| SplitFedV2 | 전원 fullSD/Server Gradient, SD CE1, 개별Server Job 처리 | 동기 full50,000장 round |
| FedOptima | 기존 저자 비동기 엔진/counter scheduler/지연 집계/로컬 보조 분류기, 유한 SD upload credit | 비동기 완료 local50,000visits 관측 |

NA-SFLv6는 SD100% 변형이 아니다. Slow500장에서는 매 round13+13+13+12=51개 개별SD와 전체배치 Prototype을 사용한다. RatioOpt/새 Contrastive/Gradient Estimation은 추가하지 않는다. FedOptima의 별도 로컬 보조 분류기는 원래 알고리즘에 필요한 요소다. 저자 VGG5의 Conv16+Pool+Dense 아이디어를 공통 cut2 입력64×8×8에 맞췄으며, 모든 방법의 backbone은 앞서 검증한 프로젝트 VGG5다. 논문 원본 환경 재현으로 표현하지 않는다.

FedOptima의 집계 주기는 기존24배치/3,000장 대신 현500장 한 local epoch에 해당하는4배치다. 비동기 관측은 모든 Client가 한 번씩 epoch를 끝냈다는 뜻이 아니다. 동일 seed/분할/초기 Client·Server hash 및 keyed 전송률을 검사하지만, 비동기 도착·스케줄 순서와 관측별 Client 노출량은 달라질 수 있다.

## 종료와 시간·checkpoint

Native 두 방법은 초기 모델 배포부터 clock을 시작하며 초기 Test도 보수적으로 예산에 포함한다. FedOptima는 기존대로 초기 모델 배포부터 watchdog clock을 시작한다. 데이터/모델 준비와 Mininet 최초 생성은 학습 clock 밖이다. 정확도–시간 그래프는 각 방법의 실제 배포부터 평가 완료까지의 elapsed를 사용하고, 모델 전송/집계/평가/네트워크 갱신을 포함한다.

Native 작업은 deadline을 배치/서버 서비스 진입 및 worker 감시 루프에서 확인하여 취소한다. 실행 중 CUDA kernel과 I/O 정리는 유한한 종료 구간을 가질 수 있으며, 정리 시간은 학습 clock과 구분한다. 매 완료 round의 checkpoint를 새로 저장하므로 deadline으로 잘린 tail 모델 대신 **마지막 완전한 round의 모델**을 남긴다. 미완료 round는 정확도 평균에 포함하지 않는다. `budget_partial_round.json`과 `budget_partial_jobs.jsonl`에 tail 계측을 보존한다. FedOptima는 기존 비동기 최종 모델/정리 정책과 실제 local visit 통계를 유지한다.

Native deadline tail의 전체 수신→서비스 큐를 완전히 복원하지 못하는 경우, 그래프와 manifest에 **tail 미측정·완료 round만의 최대값**을 명시한다. 전체 실행 최대 큐라고 단정하지 않는다. Primary 큐는 수신완료→서비스이며 내부 enqueue→dequeue 곡선은 구분해 표시한다. FedOptima는 실제 scheduler SD sample buffer를 사용하며 가짜 Job FIFO를 만들지 않는다.

## 검증과 실행 관리

모든 실행은 기존 `hsfl-keepalive` 컨테이너를 사용한다. 모델 없는 제어/meta/data/socket/plot 검사82개를 통과했고, GPU0 VGG5 및 FedOptima Aux의 B128/B116 실제 CUDA Forward/Backward도 확인했다. 독립 읽기 전용 검토의3개 Important 지적(취소 후 TCP 정리 확인, deadline tail의 정직한 그림 범위, 수신→서비스 기준 최대 큐)을 재현 제어 RED→GREEN으로 보완했다. 패키지 설치나 GPU/CPU 전체 모델 회귀 suite는 없다.

각 child 시작 직전 GPU0가 비어 있는지 확인한다. 다른 작업이 확인되면 `skipped_busy`로 중단하며 외부 작업을 기다리는 큐를 만들지 않는다. 세 짧은 실제 Mininet 실행과 모델/데이터 동일성 감사가 모두 통과해야 fresh 본학습을 시작한다. 검증 자체는 v6의2평가 이동평균 종료·SplitFedV2의 짧은55초 deadline 종료·FedOptima의 전원 partial-batch/실제 통신을 시험하며 본학습75% 결과로 해석하지 않는다.

실행 관리 파일은 `supervisor.py`, `worker.py`, `settings.json`, `inputs/`다. 소스는 `launch_bundle/source_snapshot/`에 동결했다. 기존 의존성 사본을 포함한649개 파일 및 관리11개 입력의 SHA를 검사한다. 활성 실행 중 이 Python/YAML/관리 입력을 바꾸지 않는다. 상태·로그·산출 JSON/CSV/그림은 실행기가 갱신한다. 이 작업의 source는 별도 사본이므로 기존 결과를 재작성하지 않는다.

검증 완료 뒤의 본학습 명령은 다음과 같다. 이미 실행 중이면 중복 실행하지 않는다.

```bash
docker exec -d -w /workspace/HSFL/src \
  -e CUDA_VISIBLE_DEVICES= -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=2 \
  hsfl-keepalive bash -c 'exec python -u results/20261109_vgg5_100_target75_gpu0/supervisor.py --main-only > results/20261109_vgg5_100_target75_gpu0/supervisor_main.log 2>&1'
```

부모는 CUDA context를 만들지 않으며 각 child에 GPU0 UUID만 노출한다. 최대 학습 예산 합계는 **세 방법30시간**이며, 목표 달성 시 해당 방법은 일찍 종료된다. 초기화·최종 정리와 그래프 저장의 실제 wall은 별도 기록한다. 평가 시간은 위 학습 clock에 포함된다.

## 산출물

완료된 각 run의 `standard_plots/`에 다음 PNG/PDF 네 쌍과 `four_plot_manifest.json`을 저장한다.

1. `accuracy_vs_round`: FedOptima는50k-visit 관측임을 명시.
2. `accuracy_vs_time`: 실제 누적시간.
3. `representative_round_timeline`: 실제 학습시간 중앙값에 가장 가까운 round 또는 실제 비동기 관측 window.
4. `maximum_queue_snapshot`: Primary 큐 정의와 측정 범위를 명시한 실제 snapshot.

방법 완료 시 `audits/main_방법.json`, `comparison.json`, `comparison.csv`와 세 방법을 함께 그린 `comparison_accuracy_vs_round`, `comparison_accuracy_vs_time`을 갱신한다. 최종 전체 완료는 `completion_audit.json`과 `status=completed`로 확인한다. 시작·큐 등록·Smoke 통과는 본학습 완료가 아니다.
