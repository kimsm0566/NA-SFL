# v7 Small Lambda와 10round Warmup 비교

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


작성일: 2026-11-07 (Asia/Seoul).

수정일: 2026-11-07 14:41 KST — 전체 완료 결과와 원시 재집계 확인 추가.

## 완료 결과

전체7조건이06:24 KST에20round씩 정상 종료했다. 실행 관리 프로세스도 종료됐고 GPU1은 비어 있다.02:39 시작부터 전체 약3시간45분, 조건별 학습~평가31.43~32.10분이다. β=.1·τ=.1과 MSE를 유지했다.

| 조건 | Local 시작 | 최종 정확도 | 마지막5R 평균 | 마지막10R 평균 |
|---|---|---:|---:|---:|
| 원래v6 λ0 | 없음 | 48.81% | 47.648% | 46.182% |
| λ.05 | R2 | 48.10% | 45.536% | 44.785% |
| λ.1 | R2 | 48.99% | 47.290% | 44.986% |
| λ.5 | R2 | 32.52% | 37.224% | 36.462% |
| λ.05 +10R Warmup | R11 | 48.27% | 46.936% | 44.465% |
| λ.1 +10R Warmup | R11 | 49.57% | 48.020% | 45.647% |
| λ.5 +10R Warmup | R11 | 40.90% | 41.262% | 41.347% |

Warmup 조건의 같은 λ 대비 마지막5R 평균은 각각+1.400/+0.730/+4.038%p 높았다. 가장 높은 λ.1 Warmup도 기준선 대비 마지막5R은+.372%p지만 마지막10R은−.535%p다. 단일seed20round이며 평균 구간에 따라 우열이 바뀌므로 정확도 개선을 입증했다고 해석하지 않는다. λ.5는 두 시작시점 모두 기준선보다 낮다. 실제 Local/Server gradient비율 중앙값은 λ.1 Early/Delayed2.834/2.098%, λ.5는23.659/15.751%였다.

원시20round×7의 정확도·평균을 재계산하고 실제 Local적용 Early2280/Delayed1200group·warmup Anchor0/이전round version·네트워크정리·각 source175개와 보존된 artifact SHA를 다시 확인했다. 과거4개 final checkpoint는 기존 전역최신5개 정책에 따른 삭제 대장과 당시 SHA를 대조했다. 원시지표/config/source/manifest는 보존되며 새 학습/모델 재평가/CPU모델 연산은 없다. [재집계 확인 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1083).

[정확도 비교 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1084)

[비교CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1085) · [Warmup 차이 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1086). 아래 실행 시작 기록은 이력이다.

사용자는 λ=.05/.1/.5를 시험하고 Contrastive를 10round 뒤부터 적용하도록 요청했으며, 후속 답변에서 **기준선까지 모든 조건을 20round로 맞추는 비교**를 선택했다. 현재 완료 여부와 실행 중 조건은 [status.json — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1087)을 우선한다. 100round 자동 실행은 없다.

02:39 KST GPU1에서 시작했다. Supervisor366316, 첫 child366323이며 첫 조건은 Early λ=.05다. 실행 시작은20round 완료를 뜻하지 않는다. 실행 중 소스175개와 GPU0 canonical166개는 수정하지 않는다.

## 조건과 실행 순서

| 순서 | 조건 | Local Contrastive 적용 | 총 round |
|---|---|---|---|
| 1–3 | λ=.05/.1/.5 | Round2..20 | 각각20 |
| 4–6 | λ=.05/.1/.5 + Warmup | Round11..20 | 각각20 |
| 7 | 원래 NA-SFLv6 기준선 λ0 | 없음 | 20 |

모두 fresh seed42로 초기화한다. 원래 v6 Prototype+RandomSD10%/2 in-flight·2batch gradient평균/DualBN/SD.8+Proto.2를 유지한다. MSE β=.1, Temperature τ=.1은 고정이다. 현재 GPU0 네 방법 비교의 Prototype 제거·SD100% 조건과 다르다.

ResNet18 CIFAR-stem/cut2, CIFAR10·10명×3000장·Dirichletα.1·B128/마지막56, Adam.001/wd.0005, Client F.3/B.6초 조건이다. 실제 Mininet TCP·독립 링크·Fast8명100/100Mbps, Slow0·5 UL20/DL50Mbps·RTT10ms, Client별 UL/DL 독립 round별±10%(seed42)를 유지한다. 모든 방법은 같은 round별 속도표를 사용한다.

Warmup은 Round1..10에 Local Contrastive Loss/gradient 계산과 Anchor DL을 생략하는 뜻이다. Server SD/Prototype/MSE, Global Prototype 집계, Client Server-gradient 업데이트와 FedAvg는 계속 수행한다. Round11은 완료된 Round10의 Global Prototype을 Anchor로 사용한다. 진단용 Server gradient norm 기록 등 v7 계측은 남아 있다.

## 구현과 사전 확인

완료된 Probe의 검증 소스174개를 새로운 [launch_source — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1088)로 복제했다. `utils/na_sfl_config.py`의 선택적 `local_contrastive.start_round`, `utils/na_sfl_contrastive.py`의 inclusive gate, `utils/na_sfl_train.py`의 같은 gate를 이용한 Anchor 전송만 변경했다. 과거 키가 없는 설정은 기존 Round2 동작과 정규화 형태를 유지한다.

- 신규 no-model 제어 검사15개: 구현 전 RED9개 실패, 구현 후 기존 검사 포함50개 통과.
- 전송·집계·보고서 제어 검사까지138개 통과. [로그 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1089).
- 조건 순서·실패 후 중단·Round11 경계 감사에 대한 관리 검사8개 통과. [로그 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1090).
- 새 소스175개 동결, 기존 Probe174개와 GPU0 canonical166개 SHA256 불변 확인. [사전 확인 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1091).
- 기존 hsfl-keepalive 컨테이너 GPU1 UUID `GPU-029a0a4c-92bf-adf8-8c9f-2b082a20dd50`에서 CUDA tensor 실제 할당 확인.

CPU 모델 연산·GPU 회귀 suite·추가 Probe·새 패키지 설치는 수행하지 않았다. 학습은 GPU1만 사용한다. 기존 GPU0 실행과 과거 raw 결과/실행 소스는 보존한다. 최종모델은 실험별1개·프로젝트 전체 최신5개 정책이므로 7조건 모든 모델을 영구 보관하지는 않는다. 원시 지표/config/source snapshot/manifest는 보존한다.

## 실행과 자동 확인

전체 실험 설정과 순서는 [settings.json — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1092), 실행 관리는 [study.py — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1093)에 있다. 기존 출력이 있으면 덮어쓰기를 거절하며, 조건 하나가 실패하거나 완료 감사에 실패하면 이후 조건을 실행하지 않는다.

```bash
docker exec -d \
  -w /workspace/HSFL/src/results/20261107_v7_small_lambda_warmup_gpu1 \
  -e CUDA_VISIBLE_DEVICES=GPU-029a0a4c-92bf-adf8-8c9f-2b082a20dd50 \
  -e OMP_NUM_THREADS=2 -e NA_SFL_CONTAINER_NAME=hsfl-keepalive \
  hsfl-keepalive python -u study.py
```

실행기는 위 사본 디렉터리에서 각 조건의 `python -u run_exp_main.py --config <inputs/condition.yaml>`을 순차 실행한다. 각 조건은20round·600,000 Client visits·Client2400/Server4800 updates여야 한다. Early는2280개 Local 적용 group, Delayed는1200개 group이어야 한다. Warmup에는 Local gradient와 Anchor payload가0이고, 활성 round에는 이전 round version 및10class Anchor5288bytes/client의 실제 TCP DL을 감사한다. 공통 초기 모델/데이터/분할/속도표와 네트워크 drain/cleanup·artifact/source SHA도 검증한다.

각 완료 뒤 `comparison.csv/json`, `accuracy_comparison.png/pdf`, `audits/<condition>.json`이 갱신된다. R10 정확도와 R6..10 평균, R20 정확도와 마지막5/10round 평균, 실제 Local/Server gradient 비율·cosine·LocalCUDA시간·실행시간·메모리를 기록한다. 전조건 완료 후 `warmup_comparison.json`에 같은 λ의 Early/Delayed 및 기준선 대비 마지막5round 차이를 저장한다. 단일seed의 짧은 실험이며 원인 확정이나100round 성능 보장은 아니다.

[계획과 작업 기록](PLAN.md) · [선행 고정 λ 10round 실험](../03-v7-fixed-lambda/README.md) · [검증된 Probe와 원래 설정](../02-v7-probe-gpu1/README.md).

02:40 KST 첫 조건의 실제 Round1 완료를 확인했다(30,000 visits·Client120/Server240 steps·Anchor0). Test16.52%는 첫 라운드 진단치다. GPU1 UUID와 native source snapshot175개를 재검증했다. [실행 확인 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1094). 전체7조건은 계속 실행 중이며 R11 경계의 실제 확인은 해당 조건 완료 감사에서 수행한다.
