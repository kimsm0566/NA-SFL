# NA-SFL Gradient Estimation: Prototype 2×2 비교

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


## 완료 확인 — 2026-11-08

진단2R와 **A~D 각각 fresh20R 모두 정상 완료**, 완료 감사와 모든 native artifact/4종 PNG·PDF/SHA를 재확인했다. 현재 `recovery_01/status.json=completed`이며 아래 재개 문단은 이전 이력이다. 원래 root 실패 상태·동결 source196/관리11/복구4·기존 모델은 보존했다.

| 조건 | 최종 정확도 | 최고 | 마지막5R 평균 | 마지막10R 평균 | 누적 초 | 평균 학습 초/R | Server 학습 idle | Queue 평균/최대 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A: SD-only | 45.79% | 45.79% | 42.468% | 40.498% | 1669.197 | 72.270 | 71.56% | .1745/7 |
| B: SD+GradEst | 45.89% | 45.89% | 41.764% | 40.546% | 1661.711 | 71.860 | 71.52% | .1834/8 |
| C: Proto+SD | 41.32% | 47.78% | 41.934% | 42.103% | 1692.992 | 72.790 | 69.82% | .1874/7 |
| D: Proto+SD+GradEst | 46.90% | 46.90% | 43.378% | 41.714% | 1698.813 | 72.993 | 69.77% | .1973/8 |

B−A 마지막10R는 +.048%p, D−C는 −.389%p이며 마지막5R에서 D−C는 +1.444%p다. 단일seed20R의 최종 한 지점 개선만으로 안정적인 Gradient Estimation 이득을 단정하지 않는다. 같은 클래스 donor coverage는 Slow에서93.126%지만 실제 미전송 Gradient의 정답 정확도를 측정한 것은 아니다. 모든 조건에서65% 이상 TTA는 미도달이다.

[전체 비교 CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1218) · [비교 JSON — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1219) · [라운드/정확도 비교 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1220) · [시간/정확도 비교 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1221) · [부모 완료 재확인 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1222).

완료 조건별 표준 네 그림(각 PNG와 같은 폴더에 PDF/manifest):

- A_sd_only: [라운드/정확도 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1223) · [시간/정확도 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1224) · [대표 라운드 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1225) · [최대 Queue — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1226)
- B_sd_grad_est: [라운드/정확도 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1227) · [시간/정확도 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1228) · [대표 라운드 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1229) · [최대 Queue — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1230)
- C_proto_sd: [라운드/정확도 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1231) · [시간/정확도 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1232) · [대표 라운드 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1233) · [최대 Queue — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1234)
- D_proto_sd_grad_est: [라운드/정확도 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1235) · [시간/정확도 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1236) · [대표 라운드 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1237) · [최대 Queue — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1238)

## 이전 확인 이력: A20R 완료·B~D 복구 재개

**현재 상태는 [recovery_01/status.json — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1239)을 확인한다.** 원래 root의 `status.json`은14:56 실패 이력으로 보존한다. 15:51:58 KST에 GPU0 compute process0/사용률0%/가용23.6GiB 재확인 후 복구 관리자555488을 시작했다. 완료된 A/진단은 새로 검사하여 재사용하고 B→C→D만 각각20R 실행한다. 같은 source196/원래입력·초기화·분할·sampling/trace를 사용하며 A 재학습이나100R는 없다.

실제 재검사를 통과해 B(ProtoOFF/GradEstON)의20R child555508 시작을 확인했다. 현재 B 학습 중이며 C/D는 B 완료 감사와 매시작 idle 검사 뒤에만 진행한다. 전체 비교 결과는 아직 없다.

GPU0 A(SD-only/ProtoOFF/GradEstOFF)는20R 학습을 정상 완료했다. 다만14:56 KST 완료 검사에서 `per_job.jsonl`을 고정해서 읽는 관리 코드가 실패했고 B/C/D는 시작되지 않았다. SD-only W2 backend는 실제로 `pipeline_jobs.jsonl`을 저장한다. Proto backend의 raw `per_job.jsonl`과 파일명이 다르며, 학습 실패나 원시 로그 유실이 아니다. 기존 source196/관리11·원시 결과와 실패 상태를 그대로 보존하고 관리·보고 독립 사본에서 실제 파일명을 지원하도록 복구한다. A와 진단을 재학습하지 않는다.

| A20R 측정 | 결과 |
|---|---:|
| 최종 / 관측 최고 Test | 45.79% /45.79%(R20) |
| 마지막5R /10R 평균 | 42.468% /40.498% |
| 학습·집계·평가 누적 | 1,669.197초(27분49초) |
| 학습 구간 평균 /round | 72.270초 |
| Fast /Slow Client idle(학습 구간) | 93.54% /94.47% |
| Server 서비스 기준 idle(학습 구간) | 71.56% |
| 수신→서비스 Queue 평균 /최대 | .1745Jobs /7Jobs |
| 수신→서비스 평균 대기 | .05254초 |
| 모델전송 포함 UL /DL | 65.065GB /65.087GB |
| Client visits /Client Steps /Server Steps | 600,000 /2,400 /4,800 |
| 실제 서버 SD 수 | 492,200 |
| 65/70/72/74% TTA | 모두 미도달 |

Idle은 평가·FedAvg를 제외하고 연산 pacing/준비를 busy로 센 학습 구간 비율이며 물리GPU사용률이 아니다. 통신은 application wire bytes의 decimalGB, 초기 모델배포·round별 모델UL·FedAvg DL 포함이며 TCP/IP/link overhead는 제외한다. A는 EstOFF이므로 Gradient Estimation의 성능 효과는 아직 비교할 수 없다.

모델 없는 CPU 집계로 기존43artifact hash·Mininet closed/cleanuperror0·자체 최종모델 finite후폐기를 확인했다. [A 집계 JSON — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1240), 같은 폴더의 client/round/gradient cost/tta CSV와 입력 hash가 근거다. 완료 감사의 파일명 복구와 B~D 재개 상태는 별도 recovery 기록을 따른다.

복구 변경은 `recovery_01/job_reader.py`, `supervise.py`, `report.py`, `test_recovery_cpu.py` 네 파일뿐이다. raw `per_job.jsonl`이 있으면 우선하고, 없으면 실제 `pipeline_jobs.jsonl`을 읽으며 선택 파일명/SHA를 감사·보고에 남긴다. 기존원본 파일/상태/로그/관리11map은 변경하지 않았다. 파일명 회귀 제어5개와 실제 완료 진단480Jobs/56artifact 및 A4,800Jobs/43artifact의 전체 감사를 통과하고, 부모가5개 제어를 다시 실행·diff 검토·관리4개SHA를 동결했다. 모든 검사는 기존 컨테이너 CPU만 사용했으며 학습 재실행은 없었다.

복구 실제 명령(현재실행 중이므로 중복실행하지 않음):

```bash
docker exec hsfl-keepalive python -u /workspace/HSFL/src/results/20261108_na_sfl_v7_grad_estimation/recovery_01/supervise.py
```

비교 CSV/JSON·정확도 비교 그림·전체 run 네그림 연결 manifest는 전체 완료 후 `recovery_01/`에 저장한다. 각 run의 네 그림은 원래 각 `standard_plots/` 경로다. 현재 완료감사는 `recovery_01/completion_audit.json`을 따른다. busy면 즉시 skipped_busy/후속실행없음, 별도대기큐없음이다.

A의 표준 네 그림(같은 폴더에 PDF 및 manifest):

1. [라운드–정확도 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1241)
2. [실제시간–정확도 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1242)
3. [대표 라운드 SD 도착·서버 처리·Queue — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1243)
4. [최대 Queue 스냅샷 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1244)

2026-11-08 사용자 명세 구현·진단·짧은 실험. 과거 Local Contrastive v7과 다른 **`v7_gradient_estimation` 실험 모드**다. 실제 method backend는 기존 W2 Pipeline을 재사용하고 새 `grad_estimation` config가 opt-in한다. 기존 v1~v7 canonical Python/YAML·결과는 변경하지 않는다.

## 설계와 실행 범위

두 작업은 독립적이다. GPU1의 원래 v6 IID는 기존 DualBN/MSE/Prototype+SD10%를 유지하고 약7200초를 배정한다. GPU0의 이번 A~D는 Non-IID α.1·공통BN·MSE없음·별도warmup없음으로 새로 시작한다. 처음 확인한 두 GPU는 idle였으며 각 실제 실행 직전에 다시 검사한다. 타 작업이 사용 중이면 새 실험을 실행하거나 기다리는 큐를 만들지 않고 `skipped_busy`를 남긴다. 이 작업이 소유한 순차 A~D 실행 순서는 유지한다.

| 조건 | Prototype | SD Gradient Estimation | Server Loss |
|---|---|---|---|
| A | OFF | OFF | mean SD CE1 |
| B | OFF | ON | mean SD CE1 |
| C | ON | OFF | .8 mean SD CE + .2 count-weighted ProtoCE |
| D | ON | ON | .8 mean SD CE + .2 count-weighted ProtoCE |

ResNet18/CIFAR10 cut2·10×3000·seed42·B128/last56·Adam.001/wd.0005·새HASFL FLOPs Client1~2/Server20·Fast100/100/Slow0·5 20/50Mbps·RTT10/±10% 동일 trace를 유지한다. W2·두Forward당 평균gradient/한ClientAdam·Job당한ServerAdam·FCFS를 유지한다. Fast는SD100%, Slow는무작위SD13/6개다. Prototype ON에서는 Fast도 full-batch Prototype을 실제 HYBRID_JOB에 포함한다. 기존 v6 Fast의 Server측 Prototype 생성과 통신량이 달라지는 점을 기록한다.

## 알고리즘 계약

Client의 원래 full-batch graph/version을 보관한다. 비동기 upload 제출 후 동일 Client CUDA stream에서 GAP/L2·same-class top3·temperature.1 softmax 가중치를 detached cache로 만든다. 서버 응답을 받으면 selected SD CE gradient만 m/B로 바꾸고 미전송 SD에 보간한다. 받은 gradient에 포함된 .8을 다시 곱하지 않으며 ×10도 없다. 같은 클래스 donor가 없으면 SD경로0, Prototype ON이면 별도 Prototype gradient는 남긴다. Prototype gradient는 SD 보간에 섞지 않고 원래 differentiable mean 경로의1/n을 유지한다.

예상 donor와 가중치 계산은 별도 graph를 만들거나 Client parameter를 갱신하지 않는다. Prototype ON의 두 server leaf는 독립적이므로 선택SD의 gradient는 SD CE만, Prototype gradient는 ProtoCE만 담는다. 진단에서는 같은 forward/loss의 per-loss parameter VJP합과 실제 combined backward를 비교한다. 추가 forward/BN갱신/optimizer step을 만들지 않는다. Phase2에는 진단용 server VJP를 끈다.

Phase1은 fresh C/EstOFF 2R에서 실제 선택gradient만 사용한 LOO(ClassMean/NN/weightedTopK)와 분리검증을 수행한다. Fast/Slow·round·class coverage·cos/L2/norm·uncovered·추가시간을 기록하며 전체SD 추가업로드는 없다. Phase2는 이 초기값을 재사용하지 않고 A~D 각fresh20R, R1부터 정상학습한다. LOO는 Phase2의 각 Client/round 첫batch만 측정해 비용을 제한하고 동일하게 적용한다. Estimator자체는 Slow의 매batch에 적용한다. 100R·추가Scaling-only실험은 자동실행하지 않는다.

ON/OFF는 selected mean CE와full-batch근사 정규화가 함께 달라진다. 별도 `scaling_only` 옵션은 구현하되 이번 A~D에서는false다. Sampling과 loss weighting도 Prototype ON/OFF에 따라 달라지므로 순수 정보효과로 단정하지 않는다. LOO는 BN이 섞인 selected batch 안의 진단이며 실제 미전송gradient 정확도의 증명이 아니다.

## 보존과 산출물

코드는 `src/results/20261108_na_sfl_v7_grad_estimation/working_source/`의 독립사본이다. 이전180파일SHA를 먼저 확인했다. 새 helper/client/server 및 필요한 copy opt-in hook만 추가하고 원래사본/canonical을 보존한다. 실제GPU 모델 연산만 허용하며 CPU는 제어·typed protocol·합성tensor산술/plot만 사용한다. 새패키지/컨테이너/GPU회귀suite/GitHub게시는없다.

모든 run은 source/config/raw/checkpoint보존감사와 표준4종 PNG/PDF를 만든다. 20R 진단용 자체모델은 검증 후 폐기해 기존 checkpoint를 보존하고, IID 본학습은 자기최종1개를 별도로 보관한다. 비교CSV/JSON·last5/10·accuracy/wall·통신·queue/idle·추정진단·추가시간·메모리·재현명령을 보고한다. 완료는 상태 파일과 실제 감사를 확인한다.

## 구현과 검증

분리 사본의 새 파일은 `utils/na_sfl_gradient_estimation.py`(순수tensor 추정/LOO), `na_sfl_grad_est_client.py`, `na_sfl_grad_est_server.py`, `na_sfl_grad_est_config.py`, `na_sfl_grad_est_validate.py`다. 기존 copy의 config/train/runtime에 opt-in hook을 연결했고 canonical 파일은 수정하지 않았다. 원래180개와 canonical30개 SHA 보존을 확인했다. 실행 사본은 Python/YAML196개이며 `source_sha256.json`으로 동결한다.

모델없는 제어81개, 실제CUDA의 Client/Server 수치9개, 관리자/보고12개를 통과했다. CUDA 검사는 A~D의 B128/last56 원래graph에 대한 명시적 수식·가중CE·Prototype1/n·그룹평균1/2·한Adam의 일치와 서버 loss별 VJP합/BN counter를 확인했다. CPU 검사는 모델 학습을 하지 않는다. 합성 보고 검사로 2R진단+4×20R의 CSV/JSON/PNG/PDF, last10·undefined/null·idle구간 합집합·모델전송 byte 중복방지를 확인했다. 이는 실제 학습 완료나 실제 미전송 gradient 정확도 검증이 아니다.

표적 수치 검사는 `tests/test_grad_est_server_cuda.py`와 `tests/test_na_sfl_grad_est_client_cuda.py`다. 순수 수학·제어 검사는 `test_na_sfl_gradient_estimation_cpu.py`, `test_grad_est_server_control.py`, `test_na_sfl_grad_est_config_cpu.py`, `test_na_sfl_grad_est_trace_cpu.py`, root `test_management_cpu.py`에 있다. 활성 실행 중 같은 GPU에서 이 검사를 다시 실행하지 않는다. 모델/gradient 검증은 CUDA에서만 수행했고 기존 GPU 회귀 suite는 실행하지 않았다.

## 명령과 결과 위치

2026-11-08 **14:23:52 KST**에 GPU0 compute process0/사용률0%/가용메모리 약23.6GiB를 확인하고 supervisor538001을 시작했다. 소스196개/관리·입력·동결map11개를 동결했고 수학·Client/Server·연결부·관리/보고 독립검토에서 실행 차단 문제는 없었다. 이는 진단과 A~D가 모두 완료했다는 뜻이 아니다. [실행 확인 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1245)과 상태 파일을 따른다.

다음은 실제 실행에 사용하는 관리자 명령이다. 모든 Python은 기존 컨테이너 안에서 실행한다. 각 child 직전에 GPU0 UUID의 compute process/사용률/가용메모리를 확인하며 busy면 즉시 중단한다. 중복실행 잠금과 기존 output 덮어쓰기 거절을 사용하므로 완료/실패 디렉터리에서 이 명령을 다시 실행하지 않는다. 재현할 때는 새 날짜·설명 결과 폴더에 같은 동결 소스를 복사하고 입력의 result_path를 새 경로로 지정해야 한다.

```bash
docker exec hsfl-keepalive python -u /workspace/HSFL/src/results/20261108_na_sfl_v7_grad_estimation/supervise.py
```

관리자는 `inputs/diagnostic_proto.yaml`을 먼저 실행·감사하고, 이어 `A_sd_only.yaml`, `B_sd_grad_est.yaml`, `C_proto_sd.yaml`, `D_proto_sd_grad_est.yaml`을 순차 실행한다. 실행 CLI는 각 입력에 대해 `working_source/run_exp_main.py --config <입력>`이다. Config의 `smoke_test: true`는 이 유한 실험의 자체모델 검증·폐기에 쓰며 CLI `--smoke-test`를 추가하지 않는다. 후자를 추가하면 round가2로 제한된다.

- [상태 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1246): 현재 조건·완료 round·선행 완료 목록. `completed`와 실제 완료 감사가 있어야 전체 완료다.
- `completion_audit.json`: phase별 data/초기값/전체 input·선택indices·실현network prefix, gradient/steps/drain/source/artifact 검사.
- `diagnostic_proto/na_*/standard_plots/`, `A_sd_only/na_*/standard_plots/`부터 D까지: 각 run의 표준4종 PNG/PDF와 hash manifest.
- 전체 종료 후 root의 `comparison.csv/json`, `loo_samples.csv`, `loo_summary.csv/json`, `server_diagnostic_summary.csv/json`, `gradient_estimation_jobs.csv`, `client_metrics.csv`, `round_metrics.csv`, `tta_crossings.csv/json`, `accuracy_vs_round/time.png/pdf`: 비교 지표와 진단. `common_four_plots.json`은 모든 run의 네 그림을 연결하고 `report_manifest.json`은 원시 입력 hash와 해석 범위를 기록한다.

## 실제 Phase1 완료 및 Phase2 시작

2R·60,000 Client visits·480Jobs·Client240Steps·Server480Steps를 완료했고, 480개 모두 selected-only LOO와 SD/Proto VJP 분리를 통과했다. 실제 combined gradient와 분리합의 관측 최대 상대오차는0이었다. 네트워크 closed/drain·자체모델 finite후폐기·원시56artifact hash·196source와관리11개 불변을 확인했다. [완료 감사 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1247), [진단 요약 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1248).

| LOO 방법 | 전체 cosine | Slow cosine | Slow 상대L2오차 | Slow 추정/실제norm |
|---|---:|---:|---:|---:|
| Class Mean | .623 | .475 | 1.045 | .913 |
| Nearest Neighbor | .598 | .437 | 1.181 | 1.118 |
| Weighted Top-k | .674 | .493 | 1.039 | .958 |

Slow의 LOO donor 확보율은93.689%다. 이는 **선택된 SD를 하나씩 제외한 진단**이며 미전송 SD의 실제 gradient와 비교한 값이 아니다. Top-k의 관측 cosine은 상대적으로 높지만 오차가 작거나 학습 성능이 개선된다고 단정하지 않는다. Phase1에서는 estimator를 적용하지 않았으며, 진단 모델을 이어 학습하지 않는다.

**14:28 KST에 fresh A SD-only 20R**(child539544)을 시작했다. 이후 B→C→D 각각fresh20R를 실행·감사한다. 실제 초기모델/분할/입력/선택indices/network의 공통prefix는 각 조건 완료 후 검사하며, 실패 또는 다른 GPU 점유 발견 시 다음 조건으로 넘어가지 않는다. 현재20R 전체 비교는 미완료다.

완료된 진단 run의 표준 네 그림(PNG; 같은 폴더에 PDF와manifest):

1. [라운드–정확도 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1249)
2. [실제시간–정확도 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1250)
3. [대표 라운드 SD 도착·서버 처리·Queue — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1251)
4. [최대 Queue 스냅샷 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1252)
