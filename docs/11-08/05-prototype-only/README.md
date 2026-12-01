# All-client Prototype-only — 2026-11-08

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


## 완료 비교 — 2026-11-08 17:44 KST 재확인

**A~E 전원 GPU0에서 각fresh20R 완료**했다. E 본학습은17:43KST 완료감사PASS이며 부모가4800PROTOJobs/600kvisits/21714Prototypes·개별SD0·Client2400/Server4800Steps·A동일초기값/분할/입력/rate·56nativeartifact/스냅샷182/관리9·기존7모델보존/드레인/Mininetclosed·GPU0idle을 재확인했다. 아래17:31시작/실패·복구 문단은 이력이다.

전체시간은 native 초기 모델배포/Test부터 R20 Test까지이며 FedAvg 모델 UL/DL·평가·라운드 사이 기록을 포함한다. 별도Smoke/구현검증과 native clock 이전 데이터·모델준비, 마지막 checkpoint/plotting은 제외한다. 전체평균/R는 전체20R시간÷20으로 초기비용을 배분한 값이다.

| 방법 | 최종 % | Last10 평균 % | 학습 초/R | 전체 초/R | 전체20R |
|---|---:|---:|---:|---:|---:|
| A: SD only | 45.79 | 40.498 | 72.27 | 83.46 | 27분49.2초 |
| B: SD + GradEst | 45.89 | 40.546 | 71.86 | 83.09 | 27분41.7초 |
| C: Prototype + SD | 41.32 | 42.103 | 72.79 | 84.65 | 28분13.0초 |
| D: Prototype + SD + GradEst | 46.90 | 41.714 | 72.99 | 84.94 | 28분18.8초 |
| E: All-client Prototype only | 23.86 | 26.365 | 22.48 | 32.15 | 10분43.0초 |

전체구간 Idle(각 칸은 비율 / 평균초/R / 20R누적초; Fast/Slow는Client1명당평균):

| 방법 | Fast Client | Slow Client | Server 학습서비스 |
|---|---:|---:|---:|
| A: SD only | 94.41% / 78.79s / 1575.81s | 95.22% / 79.47s / 1589.34s | 75.37% / 62.91s / 1258.12s |
| B: SD + GradEst | 94.52% / 78.53s / 1570.60s | 95.13% / 79.04s / 1580.78s | 75.37% / 62.62s / 1252.41s |
| C: Prototype + SD | 94.66% / 80.13s / 1602.55s | 95.40% / 80.76s / 1615.13s | 74.05% / 62.68s / 1253.63s |
| D: Prototype + SD + GradEst | 94.66% / 80.40s / 1608.03s | 95.31% / 80.95s / 1619.06s | 74.02% / 62.88s / 1257.51s |
| E: All-client Prototype only | 72.94% / 23.45s / 469.00s | 66.35% / 21.33s / 426.61s | 80.29% / 25.81s / 516.26s |

Idle은 Client의 F/B·Prototype/준비·pacing 구간 합집합을 제외한 시간이다. Server는 학습서비스 start→end의 합집합을 제외한 시간으로, 전체구간 수치에서는 평가/집계도 학습서비스 외 시간에 들어간다. 실제 물리GPU idle이 아니다. 학습구간만의 비율·시간, Client그룹합/1명평균 및20R 누적은 [상세 비교 보고 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1253)와 [idle.csv — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1254)에 함께 보존했다.

E는 A보다 전체시간61.48% 단축했지만 최종정확도−21.93%p,Last10평균−14.133%p다. Queue 평균.17447→.15984Jobs/최대7→5/평균대기.05254→.01497초, Server 평균서비스.08564→.02640초다. 이번20R에서 큐병목 증가는 관찰되지 않았다. 학습서비스 idle은71.56→71.82%로 비슷하고 전체구간은75.37→80.29%다. 통신과 서버 Job당 처리량이 함께 줄었으며, 정확도 저하 원인(BN·Prototype 평균화 등)은 이 비교만으로 분리하지 않는다.

E의 표준 네 그림(같은 폴더에PDF/manifest):

- [accuracy_vs_round — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1255)
- [accuracy_vs_time — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1256)
- [representative_round_timeline — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1257)
- [maximum_queue_snapshot — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1258)

다섯방법 [라운드/정확도 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1259) · [시간/정확도 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1260) · [시간CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1261) · [검증JSON — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1262). 표준4종은 다섯조건 총40PNG/PDF를 검증했다. 새 학습/100R/GPU1 사용/기존소스변경은 없다.

사용자 승인: 전원 Prototype-only, Non-IID Dirichlet α=0.1, 20라운드. 기존 A~D/원래 v6/실행 결과를 보존한다.

## 학습 정의

배치 전체의 SD `Z`에서 클래스별 평균 `P_c=mean(Z[y=c])`를 계산한다. 전원 실제 TCP `PROTO_JOB(P, classes, counts)`만 업로드하고, 서버는 `sum_c n_c CE(server(P_c),c)/B`를 coefficient **1.0**으로 학습한다. SD CE, MSE, Contrastive, Aux, Gradient Estimation, RatioOpt, Pseudo-SD는 사용하지 않는다. Prototype Gradient는 같은 원래 Forward 그래프에 반환하며 평균 연산의 `1/n_c`를 정확히 한 번 적용한다.

공통 BN, 단일 FCFS 서버/Job당 Adam 1회, Client W2/두 Batch Gradient 평균 후 Adam 1회, CIFAR ResNet18/cut2·10×3000·B128/last56·seed42·Adam .001, Fast8/Slow0·5 네트워크 및 새 FLOPs/±10% 조건을 유지한다. 테스트는 공식 Test10k의 원본 SD를 사용한다. 학습 Prototype과 평가 SD의 분포 차이는 결과 해석에 포함한다.

2026-11-08 사용자후속질문에따른평가경로확인: E학습은정답class별평균Prototype/ProtoCE이며, 추론은`working_source/utils/sflv2.py:_evaluate`의 `server(client(batch_images))`로개별Test이미지특징을분류했다. 평가에서는Prototype을생성하지않고, SD를Mininet으로전송하지도않는다. 따라서23.86%는Prototype-only학습모델의개별샘플일반화정확도이며, 정보량압축과학습/평가특징분포차이·공통BN통계차이의기여를분리한값이아니다. 후자가실제저하원인인지추가검증하지않았다. Test정답으로class별Prototype을먼저만들어평가하면정답을추론입력구성에사용하게되므로유효한일반샘플추론과구분해야한다. 이확인에서재학습/재평가/원시지표변경은없다.

GPU0의 기존 D 조건이 끝난 뒤 같은 GPU0에서 실행한다(사용자 후속 지시). GPU1은 사용하지 않는다. 이 지정된 기존 작업의 완료만 기다릴 수 있으며, 그 뒤 다른 GPU 작업이 확인되면 실행하지 않는다. 실제 전송 Byte에는 FedAvg 모델 전송도 별도 기록한다. 큐 증가/병목 발생은 아직 가설이다.

## Implementation plan

> For agentic workers: use `superpowers:executing-plans` inline, followed by one fresh whole-change review. Git repository가 없어 결과 폴더 내 사본과 SHA로 격리한다.

**Goal:** 전원 Prototype-only W2를 검증하고 fresh20R 및 4종 표준 그래프·A~D 비교를 생성한다.

**Architecture:** 완료된 source180의 별도 `working_source`에 opt-in method를 추가하고 기존 typed Proto transport/서버 CE와 PipelineClient 그룹 관리/학습 실행기를 재사용한다. 기존 모든 source·활성 관리자는 수정하지 않는다.

**Tech stack:** 기존 keepalive Docker/PyTorch CUDA/Mininet TCP/Python/Matplotlib.

**Spec:** 이 문서의 학습 정의 및 사용자 대화.

**Global constraints:** 모든 Python/검증/plot은 기존 Docker 안에서 실행; 모델 연산은 CUDA만. 전체 GPU 회귀 suite/새 패키지/100R/GitHub 게시 없음. 기존 checkpoint/registry 보존. source 동결 후 Python/YAML 변경 금지.

**Review focus:** Fast client도 PROTO_JOB인지, last56/단일 클래스 batch의 count 정규화와 원래 그래프 Gradient, W2 groupmean/한 Adam, SD/full-upload/BN 추가 Forward 없는지, busy GPU/실패 시 후속 중지와 4그림·실제 큐 단위.

- [x] Task 1: 별도 사본에 method/config/Client/서버 opt-in 추가. 모델 없는 config·typed transport 검사 RED→GREEN; 표적 CUDA countweighted CE/VJP·W2 수치 검사.
- [x] Task 2: 단일 CLI 관리 실행기와 완료감사·A~D 비교 보고 추가. 실패/점유 guard·allPROTO/step/byte/partition/network/4그림 검증.
- [x] Task 3: 전체 변경 독립 검토 후 source/관리 SHA 동결. 기존 GPU0 D 완료감사 → GPU0 idle/CUDA 표적 검사 → 실제2R Mininet Smoke 완료감사 → idle 재확인 → fresh20R. 완료 후 4종 PNG/PDF와 비교표/곡선/queue·idle 보고.

현재 진행 상태는 `src/results/20261108_all_client_prototype_only_run02/status.json`을 우선한다. 최초/root와 run01의 실패 상태·동결 소스·로그는 보존하며 recovery_pointer.json이 현재 실행을 가리킨다.

## 실행 전 검증

- 모델 없는 제어15개 통과: 설정·typed Proto 전송, 기존 W2 설정 유지, 지정 선행작업 분기, 시간구간 합집합, 실패 시 네 그림 보존 및 주 Queue 정의. 원래 A의 정확도/492200 SD/Queue 평균.1744688726·평균대기.0525366888초·UL/DL도 새 CPU 집계기와 일치했다.
- 독립 읽기 전용 검토에서 실패/부분실행의 네 그림 저장과 최대 스냅샷의 Queue 정의 두 항목을 보완했다. 둘 다 합성 계측 RED→GREEN 후15제어를 재통과했다. 주 Queue는 완전수신→서비스 대기이며 내부 enqueue→dequeue는 같은 그림·manifest에 별도로 남긴다. 기존 그림/원시 기록은 수정하지 않는다.
- CUDA 표적5개와 실제2R Smoke는 지정된 기존 GPU0 실행이 끝난 뒤 수행한다. 통과 전20R를 시작하지 않는다. 실제CUDA 검증 전에는 준비 완료를 학습 검증 완료로 표현하지 않는다.
- 알려진 경미한 진단 지표 차이: native `round_metrics.train_server_ce_loss`는 `server_samples`(이번에는 Prototype 개수)로 Job Loss를 가중한다. 배치별 실제 Loss는 원래 B의 class-count 가중 ProtoCE1이며, 이 라운드 진단값을 전체 원본 샘플 평균 CE라고 해석하지 않는다. 학습 Gradient는 영향을 받지 않는다. 이 native 집계 변경은 보류한다.

재현 명령(컨테이너 내부 경로):

```bash
docker exec -d -e CUDA_VISIBLE_DEVICES= -e PYTHONDONTWRITEBYTECODE=1 -w /workspace/HSFL/src/results/20261108_all_client_prototype_only hsfl-keepalive sh -c 'exec python -u supervise.py > supervisor.log 2>&1'
```

관리 실행기는 중복 실행을 거절한다. 전체 완료 뒤 `REPORT.md`, `comparison.csv/json`, `round_metrics.csv`, `client_metrics.csv`, 두 비교곡선 및 본학습 `standard_plots/`의 네 PNG/PDF를 함께 확인한다.

## 실행 전 복구 기록

첫 CUDA 검사2개는 native FP32와 검증 reference의 cuDNN TF32 설정 차이로 실패했다. 기존 파일은 보존하고 run01에서 reference만 기존 `sflv2_fp32` context로 맞춰 허용오차 변경 없이5/5 통과했다. 이어 Smoke는 worker의 사전 CUDA 할당이 native busy 검사보다 먼저 실행되어 자체204MiB 프로세스를 타 작업으로 감지했으므로0R에서 중지됐다. run02는 학습 source182를 그대로 보존하고 관리 worker의 사전 할당만 제거했다. 실제 CUDA 배치는 native 모델 초기화/primitive에서 필수 검사하며 busy guard를 완화하지 않았다. 모델 없는 관리 순서 회귀는 RED→GREEN/전체16개 PASS다. GPU1/새100R/추가 패키지는 사용하지 않는다.

17:31KST 현재 run02는 CUDA5와 실제2R Smoke를 통과한 뒤 GPU0 child573266으로 fresh20R를 시작했다. Smoke480Jobs/60kvisits/2171Prototypes·개별SD0·Client240/Server480Steps·A동일초기값/분할/원본입력/네트워크rate·Mininet closed/드레인·56artifact/4종PNG/PDF·기존7모델보존을 감사했다. 초기Smoke 모델을 본학습에 이어쓰지 않는다. 본학습 source182/관리9는 실행 중 변경하지 않는다.

실제 복구 실행 명령:

```bash
docker exec -d -e CUDA_VISIBLE_DEVICES= -e PYTHONDONTWRITEBYTECODE=1 -w /workspace/HSFL/src/results/20261108_all_client_prototype_only_run02 hsfl-keepalive sh -c 'exec python -u supervise.py > supervisor.log 2>&1'
```
