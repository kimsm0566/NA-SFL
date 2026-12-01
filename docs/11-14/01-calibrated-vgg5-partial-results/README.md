# 보정 VGG5 본학습 부분 결과 — NA-SFLv6 37R 후 실패

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


2026-11-14 원시 결과 조회·집계. **두 방법 비교는 미완료**다. 11/13 13:01KST 시작한 NA-SFLv6는37round를 완료한 뒤 다음 round에서 시간 오차 검사에 걸려 실패했다. 관리자는17:01:30KST 실패로 종료했고, 오류 시 후속 차단 정책에 따라 **SplitFedV2는 시작되지 않았다.** 원래 failed 상태·소스·설정·체크포인트·로그·실패 그림은 보존했다. 이번 작업은 모델 연산 없는 기록 집계와 그림 생성이며 학습 변경·재개·추가 GPU 실험은 없다.

| 항목 | NA-SFLv6 부분 결과 | SplitFedV2 |
|---|---:|---|
| 완료 라운드 | 37 | 미시작 |
| 최고 공식 Test 정확도 | **67.20% (34R)** | 미측정 |
| 마지막 공식 Test 정확도 | **66.63% (37R)** | 미측정 |
| 마지막10회 평균 | 66.224% | 미측정 |
| 완료 구간 학습 | 13,600.912초 | 미측정 |
| 완료 구간 FedAvg | 144.710초 | 미측정 |
| **완료 구간 학습+FedAvg** | **13,745.621초 = 3시간49분5.6초** | 미측정 |
| 평균 학습+FedAvg / 완료round | 371.503초 = 6분11.5초 | 미측정 |
| 마지막 완료 평가의 원시 elapsed | 14,211.700초 | 미측정 |
| 관리자 전체 wall | 14,404.582초 = 약4시간 | 미측정 |
| 평균 대기 작업 수 | **88.613개** | 미측정 |
| 큐가 비어 있지 않은 시간 비율 | **86.947%** | 미측정 |
| 최대 대기 작업 수 | **174개 (14R)** | 미측정 |
| 연산량 환산 Server/평균Client 성능비 | 13.318757배 (목표13.321861배) | 미측정 |

시간의 주 비교 범위는 **완료한 R1~37의 학습+FedAvg**로 GPU 준비·평가·보고/저장을 제외한다. 원시 elapsed는 준비·전송·평가·보고 등 기존 native clock의 범위를 유지하고 별도 필드/CSV로 보존했다. 관리자 전체 wall에는 초기화·미완료 round·실패 정리/그림 생성도 포함된다. 미완료 round38은 정확도와 완료구간 시간/큐 집계에 포함하지 않는다. 큐 지표는0개인 시간까지 포함한 학습구간 가중평균이며 완전수신→실제서비스 대기만 센다. 처리 중·전송 중 및 미계측 실패tail은 제외하므로174개는 **완료 R1~37 범위의 최대**다.

조건은 새 FedOptima VGG5·100×500/B128/마지막116/cut2/α=.5/seed42/Adam.001, v6 Hybrid·Proto+SD10%/W2, 공통 연산8192배·기존±10% 네트워크다. 위 성능비는 연산량을 보정한 대기 포함 phase 시간의 비율이며 물리 GPU TFLOPS가 아니다. 이전 모델·보정 전 결과·원본8명 FedOptima와 섞지 않는다. 같은 보정조건의 다른 방법 결과가 없어 정확도 비교를 완료할 수 없다. 새 정확도 그림은 공통 비교 축에 관측된 v6만 표시하고 SplitFedV2/FedOptima/PiPAR의 데이터 부재를 명시했다.

## 중단 사유

오류 당시의 시간 제어 phase는 아래와 같다.

| 측정 | 시간 |
|---|---:|
| 목표 phase 시간 | 980.765ms |
| 대기 전 연산 wall | 14.171ms |
| 시간 맞춤 대기 포함 최종 wall | 1,039.925ms |
| 목표 초과 | **59.160ms** |
| 해당 phase 허용 초과 | **49.038ms (5%)** |

실제 연산 검사는 통과했으나 `aborted.wait(remaining)` 뒤의 전체 phase 시간이 허용 오차를 넘어 strict 검사에서 실패했다. 대기 종료 지연은 기록으로 확인되지만 OS 스케줄링·호스트 경합 등 세부 원인은 별도 계측하지 않았으므로 특정 원인으로 확정하지 않는다. 완료37round의44,400개 phase는 모두 당시 guard를 통과했고 Client별·Server·성능비 평균도 목표 대비1% 이내다. 이 평균 검증으로 실패한 tail의 유효성을 주장하지 않는다.

마지막 상태의 최고정확도 미갱신 횟수는 **3/30회**, 종료 reason은null이다. 따라서7시간 상한 또는30회 미개선에 의한 정상 종료로 보고하지 않는다. 마지막 완료 경계의 자체 checkpoint SHA는 확인했으며 모델 재평가·유한 tensor 재검사는 하지 않았다. 기존19항목 모델·registry와 source851/관리14/상위862SHA, 원시·기존그림24파일의 보존을 확인했고 Mininet은closed/cleanup error0이다.

## 네 종류 그림

새 산출물은 [20261114_calibrated_vgg5_partial_results — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1527)에 저장했다. 기존 native 실패 그림8파일을 덮어쓰지 않았다. 대표 round는 학습시간 중앙값367.853초에 해당하는 **R32**다. 최대 큐는 **R14,31.236977~31.897930초**,174개 대기·양의 지속시간660.953ms의 실제 멤버를 표시한다. 내부 enqueue→dequeue는 별도 점선으로 구분한다.

| 그림 | PNG | PDF |
|---|---|---|
| 라운드–정확도·비교 미완료 명시 | [그림 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1528) | [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1529) |
| 학습+FedAvg 시간–정확도 | [그림 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1530) | [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1531) |
| 대표R32 타임라인 | [그림 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1532) | [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1533) |
| 완료구간 최대 대기 큐 | [그림 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1534) | [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1535) |

[수치JSON — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1536) · [37회 정확도/시간CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1537) · [보존·집계·PNG/PDF 검증 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1538) · [실제 멤버/선택/hash manifest — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1539) · [모델 연산 없는 집계 코드 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1540).

원래 [관리자 failed 상태 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1541)와 [설정·시작 기록](../../11-13/01-calibrated-vgg5-training/README.md)은 그대로 보존한다. 자동 재개는 하지 않았다.
