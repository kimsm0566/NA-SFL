# NA-SFLv6-RatioOpt: GPU0 짧은 실험과 표준 그래프

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


## 완료 결과 — 2026-11-08 13:34 KST 확인

| 조건 | 마지막 Test | 최고 Test | 총 학습~평가 | R2–5 학습/round |
|---|---:|---:|---:|---:|
| A 원래v6 | 37.32% | 38.16% | 408.52s | 72.23s |
| B R1전체SD 후10% | 33.13% | 36.95% | 582.46s | 72.46s |
| C RatioOpt random | 32.96% | 33.74% | 662.50s | 72.70s |
| D RatioOpt class-aware | 31.45% | 37.49% | 576.99s | 72.62s |

- 최적화는 Slow0·5 모두q=.10을 선택했다. 0.10~1.00/0.05 간격의361조합 중11개 시나리오 전체에서+3% 제약을 충족한 조합은1개다. 이는 설정한 이산 격자의 예측 결과이며 연속 q의 실제 최적해를 입증하지 않는다.
- 한 Slow만15%로 올린 후보는 nominal 시간 증가0%였지만 Fast+10%/Slow−10% 시나리오에서+7.04% 또는+8.53%여서 탈락했다.
- C는보정·solver87.23초(순수solver79.98초)를 추가했고 실제R2–5 학습시간은B대비+0.331%,D는+0.229%다. 비율/전송량을 늘리지 못해 이번 검증에서는 최적화 이득을 확인하지 못했다.
- C의Slow 평균 완료예측56.57초/실제36.63초,Fast65.93/68.21초다. 전Client 평균상대오차14.65%가Slow의과대예측을숨길수있으므로실제headroom없음으로단정하지않는다.
- Class-aware의Slow class coverage는70.36→100%, R2–5 누락class발생299→0으로개선됐다. 각Slow305SD/round·둘610SD로정보량은동일하다. D는class-weightedCE도함께변경됐으며 5R단일seed 정확도개선/수렴/TTA는입증하지않는다.

| 조건 | Fast idle | Slow idle | Server 서비스 밖 | 큐 평균 대기 |
|---|---:|---:|---:|---:|
| A 원래v6 | 93.88% | 94.22% | 68.70% | 0.0635s |
| B R1전체SD 후10% | 93.96% | 94.59% | 69.00% | 0.0556s |
| C RatioOpt random | 93.96% | 94.61% | 69.08% | 0.0603s |
| D RatioOpt class-aware | 94.00% | 94.64% | 68.68% | 0.0577s |

Idle는R2–5학습구간만을분모로하며Client연산·pacing/준비,Server서비스구간을busy로센논리적비연산시간이다. GPU사용률이아니다. FedOptima의전체7200초분모와직접비교하지않는다. C의시간평균큐.199jobs/최대5jobs, Fast평균68.21초·Slow36.63초에종료했다.

| 조건 | 라운드/정확도 | 시간/정확도 | 대표 라운드 | 최대 큐 |
|---|---|---|---|---|
| A 원래v6 | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1150) / [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1151) | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1152) / [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1153) | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1154) / [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1155) | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1156) / [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1157) |
| B R1전체SD 후10% | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1158) / [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1159) | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1160) / [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1161) | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1162) / [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1163) | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1164) / [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1165) |
| C RatioOpt random | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1166) / [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1167) | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1168) / [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1169) | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1170) / [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1171) | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1172) / [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1173) |
| D RatioOpt class-aware | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1174) / [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1175) | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1176) / [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1177) | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1178) / [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1179) | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1180) / [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1181) |

[4조건 통합 라운드 그래프 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1182) · [통합 시간 그래프 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1183) · [비교 CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1184) · [완료 검증 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1185)

원시5R×4/총4800Jobs·Client2400Steps/Server4800Steps·각조건임시모델폐기·기존5개checkpoint/registry보존·소스180/관리15/native239artifact 해시를 재확인했다. 모든 실행 프로세스가 종료했고 네트워크 closed/cleanup오류0이다. 재학습·재평가·새GPU검사는하지않았다.


작성일: 2026-11-08 (Asia/Seoul). **GPU0 네 조건 각5R 정상 완료**. 아래 시작 기록은 이력이며 완료 결과가 우선한다.

사용자 신규 명세 `/home/sunmin/.codex/attachments/6dd2d689-67a2-49bd-9150-8bbcdde80103/붙여넣은 텍스트.txt`를 적용한다. 기존11월7일 GPU1 검증 source175/결과는 보존하고 `src/results/20261108_na_sfl_v6_ratioopt_gpu0/working_source/`에서 변경한다.

## 유지할 계약

원래 v6 Proto+SD/W2, CIFAR ResNet18/cut2, Client10×3000/α.1/seed42/B128+last56, Adam.001, DualBN, `.8SD+.2(ProtoCE+.1MSE)`, GlobalProto full-batch count 가중, 개별 Job당 Server1Step/두Forward당 Client1Step을 유지한다. 현재 새 FLOPs1~2/Server20과±10% Mininet을 사용한다. Fast는 fullSD를 전송하고 서버에서 동일SD의Prototype을 계산하는 기존 경로다. Slow는 full-batch Proto+선택SD를 전송한다. Fast Proto를 중복 전송하지 않는다. Client는 기존처럼 두Forward 후 도착한 gradient부터 역전파하고 모두 완료한 뒤1Step한다. 별도 all-response 대기 장벽을 추가하지 않는다.

## 신규 보완

- A: 원래v6 R1부터SD10% random. B: R1 fullSD/이후10% random(control). C: R1 fullSD/이후q* random. D: C의정확한q계획/hash를공유하고class-aware+weightedCE.
- 시나리오는 R1 측정 전송 모델을 중심으로±10%11개를 구성한다. byte slope에역변동배율만적용하고RTT/고정비용을중복합산하지않는다. 실제 미래네트워크trace는보지않는다.
- 목적은실제ceilSD수최대화, 모든ω에서후보round≤1.03×같은ω의10% round. 동률은worst abs(FastSlowgap)→worstRound→worst scenario의평균QueueWait→결정적q순이다.
- R1의 recoverable calibration/예측/solver 실패는 Fast1/Slow.1 fallback과 이유를 기록한다. 실제 학습상태/RNG 변경이나 잘못된 공유 plan provenance는 중단한다. R2 이후에는 결정된 q를 고정하므로 예측 실패가 나면 q를 바꾸지 않고 중단한다. C/D가 서로 다른 비율로 학습하는 일을 방지한다.
- Class-aware선택과CE정규화는별도옵션이다. D기본은class-weighted, random/A/B/C는mean유지. 추가×10없음/Prototype1/n/그룹1/2유지. 전체/선택class count와missing mass를명시기록한다.
- baseline/control의자체R1측정·추가probe/solver비용과reuse한D의외부비용을구분한다. R1/solver/probe는실제elapsedTTA에포함한다. 5R에서는수렴및목표정확도달성을입증하지않는다.

## 실행·산출

GPU0 UUID`GPU-7d535c37-129f-638e-71e0-06eeae4751f5`에각fresh5R, C→D→B→A순으로실행한다. C/D q는같고다른조건끼리동일seed/분할/링크표/초기값을검증한다. 100R를자동실행하지않는다. 검증모델은finite/hash검사후폐기하고기존최종모델대장을유지한다.

모든향후실험의표준그래프4종(PNG/PDF)은다음이다. `standard_plots/accuracy_vs_round`, `accuracy_vs_time`, `representative_round_timeline`, `maximum_queue_snapshot`. 대표round는trainingduration의중앙값에가장가깝게선택한다. 도착은완전수신,큐는처리중/전송중제외이며같은시각이벤트를합쳐0길이peak를만들지않는다. maxsnapshot에는실제처리Job/대기FIFO와대기·서비스구간을표시한다. 비동기FedOptima는관측window/실제counter-scheduler의SDsamplebuffer단위로명시하며존재하지않는round장벽/FIFO를만들지않는다.

별도GPU1작업은사용자확정대로직전FedOptima의ResNet18/10×3000/FLOPs/링크를유지하며partition만IID,학습wall7200초로실행한다. 논문전체조건의정확재현으로표현하지않는다. 결과는독립폴더로분리한다.

## 검증·현재 소스

제어/전송/보정/표준 그림의 모델 없는 검사106개, 관리자4개를 통과했다. GPU0 실제 CUDA 수치 검사는 class-weighted CE·q=1 mean 동등성·Prototype1/n·동일 그래프 VJP·그룹1/2·두 Forward당 한 Adam을 확인했다. 독립 코드 검토에서 지적된 fallback/provenance/유한 예측·상태 복구 경로와 중복 종료신호를 보완했다. GPU 회귀 suite나 새 패키지 설치는 실행하지 않았다.

현재 `src/`에30개 변경·신규 파일을 반영했다. 기존 파일 bytes는 [canonical_before — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1186), 변경 전후 SHA와 목록은 [canonical_promotion.json — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1187)에 남긴다. 이전 실험 소스 snapshot·원시 결과·기존 checkpoint를 덮어쓰지 않는다. GPU1 본학습은 독립 import 사본을 사용한다.

추가 호환성 검사에서는 이전 실험 전용 테스트2개가 과거 결과 경로에 의존하고, 기존 FedOptima 제어 fixture가 새 CUDA 배치 검사·trace 필드를 제공하지 않아 실패했다. 실험 전용 테스트는 동결 사본에 보존하고 canonical에는 portable 제어만 남겼다. FedOptima 테스트의 실제 CPU 모델·optimizer는 Python fake 객체로 교체해 제어16개를 통과했다. 이 추가 검사 과정에서 과거 테스트가 CPU 소형 모델 연산을 수행한 것은 운영 규칙을 충족하지 못한 검사 선택 실수였으며 후속 검사는 모델 없는 제어로 제한했다. 실제 학습 코드의 CUDA 검사를 완화하지 않았다.

```bash
# 이미 실행 중일 때 동일 폴더로 중복 실행하지 않는다.
docker exec -d -w /workspace/HSFL/src/results/20261108_na_sfl_v6_ratioopt_gpu0 \
  -e PYTHONDONTWRITEBYTECODE=1 hsfl-keepalive python -u supervise.py

# Portable 단독 5R 설정: 기존 결과를 덮어쓰지 않는 새 result_path 사용
docker exec -w /workspace/HSFL/src \
  -e CUDA_VISIBLE_DEVICES=GPU-7d535c37-129f-638e-71e0-06eeae4751f5 \
  -e PYTHONDONTWRITEBYTECODE=1 hsfl-keepalive \
  python run_exp_main.py --config configs/na_sfl_v6_ratioopt.yaml
```

진행/완료 판정은 [status.json — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1188), 각 조건의 실제 log와 `completion_audit.json`을 따른다. 완료 후 루트 `comparison.csv/json`과 각 run의 `standard_plots/`에 비교·네 종류 그림을 저장한다.

2026-11-08 **01:28:16 KST** supervisor514892 / child514893으로 C부터 실제 실행을 시작했다. 소스180개·관리15개를 동결했고 이후 변경하지 않는다. 독립 최종 검토를 통과했으며 보고서의 모델 없는 합성 검사4개와 기존 실제5R A/B 로그 스키마·고정 예측 재생을 확인했다. GPU0 CUDA 프로세스와 GPU1 IID 프로세스가 각각 지정 GPU에서 동작함을 확인했다. 아직 첫 R1 진행 중이며 네 조건 완료나 최적 q 결정을 뜻하지 않는다.

완료 시 비교표 외에 R1 비용/R2–R5 실제 시간·정수SD·class coverage·idle·예측오차·C/B 및 D/B 실제 증가율을 저장한다. native 예측 제약 충족과 실제 측정 +3% 충족을 별개로 보고한다. `report_manifest.json`은 분석 입력과 보고서 hash를 남긴다.
