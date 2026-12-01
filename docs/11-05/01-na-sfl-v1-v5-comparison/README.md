# SplitFedV2와 NA-SFLv1~v5 비교 그래프

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


작성일: 2026-11-05. 사용자 지시에 따라 완료된 **Prototype + Random SD10% Hybrid를 NA-SFLv5로 명명**하고 기존 버전과 함께 그렸다. 새 학습·모델 재평가·GPU 회귀 검사는 실행하지 않았다.

같은 v1~v5 실행의 [라운드별 Client·Server idle 비율과 시간 비교](../05-na-sfl-idle/README.md)에 학습 구간, 모델 전송 포함, 기록된 전체 FedAvg 포함 기준을 정리했다.

## 명칭과 비교 대상

NA-SFLv5는 기존 `na_sfl_proto_random_sd` 실행의 연구/표시 이름이다. Slow0·5는 전체 배치 Prototype과 Random SD10%(B128→13, B56→6)를 한 HYBRID_JOB으로 전송한다. Fast는 전체 SD, 양쪽 Loss는0.8SD/0.2Proto, Dual BN, 추론은 전원 원본 SD다. 원래 method/config/run ID·폴더·동결 소스·checkpoint·manifest는 바꾸지 않았다.

주 그래프는 SplitFedV2, SplitFedV2+Concat, NA-SFLv1/v2/v3/v4/v5의 **7조건**이다. 여기서 v3는 최초 완료된 **0.5:0.5·공통 BN 원본**을 뜻한다. v5의 직접 기준선인 v3 0.8:0.2·Dual BN은 별도 그래프로 비교해 원본 v3와 혼동하지 않게 했다.

## 정확도와 시간

| 방법 | 최종 Test | 최고 Test | 마지막10round 평균 | 누적 학습·평가 시간 |
|---|---:|---:|---:|---|
| SplitFedV2 | 74.02% | 75.20% | 72.63% | 7시간28분44초 |
| SplitFedV2 + Concat | 76.13% | 76.94% | 73.52% | 7시간27분48초 |
| NA-SFLv1 | 69.47% | 73.77% | 70.01% | 4시간55분48초 |
| NA-SFLv2 | 66.72% | 76.08% | 72.74% | 4시간55분42초 |
| NA-SFLv3 원본 | 57.46% | 62.83% | 57.54% | 3시간15분45초 |
| NA-SFLv4 | 57.67% | 58.82% | 54.29% | 3시간14분23초 |
| **NA-SFLv5** | **65.80%** | **71.44%** | **68.63%** | **3시간13분42초** |
| v3 0.8:0.2·Dual BN (직접 기준선) | 60.44% | 66.70% | 62.45% | 3시간13분10초 |

마지막10round는91~100round 원시 정확도의 산술평균이고 소수 둘째자리 half-up 표시다. v5의 정확한 평균은68.633%, 직접 기준선은62.453%로 차이는+6.180%p다. 원본 v3와의 차이에는 Loss 비중·BN 정책 차이도 포함한다.

## 통합 그래프

[라운드와 누적 시간에 따른 정확도 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0915)

얇은 선은 원시 round별 정확도, 굵은 선은 직전10round 평균이다. 평균은10개가 모두 있는 round10부터 그리며 보간·외삽은 없다. 점선은 고정 링크, 실선은 round별±10% 링크다. 시간축은 각 실행의 초기 모델 배포부터 해당 평가까지 누적 wall을 그대로 사용했다.

- [라운드 기준 PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0916) · [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0917)
- [시간 기준 PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0918) · [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0919)
- [이동평균 없는 원시 곡선 PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0920) · [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0921)
- [통합 PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0922)

## 직접 기준선 비교

[v3 Dual BN과 v5 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0923)

[직접 비교 PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0924). 두 조건은 같은 GPU UUID·초기값·분할·seed42·실제±10% 속도표이며 Fast Loss0.8:0.2와 Dual BN을 유지했다. v5는 최초70%에75round/2시간24분07초로 도달했지만 마지막10round 평균과 최종값은70% 미만이다.

## 조건과 검증 범위

공통 CIFAR10/CIFAR-stem ResNet18/cut2, Client10×3000, Dirichletα.1, seed42, B128·partial56, Adam.001/wd.0005·증강 설정과 초기 Client/Server·데이터/partition hash가 일치한다. 각300만 visits·Client24,000updates·100round 연속성을 확인했다.

SplitFedV2 두 조건은 GPU0 RTX A5000, NA 계열은 GPU1 Quadro RTX5000이다. v1/v2와 SplitFedV2는 고정 링크, v3/v4/v5는 라운드별±10% 링크다. v1/v2에는 Aux 학습이 있고 v3/v4/v5에는 없다. 따라서 시간 그래프는 **서로 다른 실험 조건의 관측값 비교**이며 알고리즘만의 속도 향상을 뜻하지 않는다. 단일 seed와 live FCFS 도착 순서 차이를 포함한다.

원시 summary/config/environment/round_metrics/partition을 원래 manifest hash와 대조했고, 분석 입력51개가 작업 전후 바뀌지 않았음을 확인했다. 새 결과는 `src/results/20261105_na_sfl_v1_v5_comparison/`이며 CSV/JSON·PNG/PDF·입력/출력 hash manifest를 저장했다. 일회성 Python 파일은 만들지 않고 기존 컨테이너의 inline CPU 분석으로 수행했다. 활성 학습 Python/YAML은 수정하지 않았다.

[비교 CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0925) · [곡선 CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0926) · [설정·버전 매핑 JSON — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0927) · [분석 manifest — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0928).

[v5 구현·실험 기록](../../11-04/05-proto-random-sd/README.md) · [v1~v4 기존 비교](../../11-04/01-na-sfl-all-methods/README.md).
