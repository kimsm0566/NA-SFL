# SplitFedV2 계열과 NA-SFLv1–v4 / 완료된100round 결과 비교

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


2026-11-04 기존 여섯 실행의 지표를 CPU로 다시 집계했다. 새 학습·GPU 회귀 suite·모델 재평가는 실행하지 않았다. 기존 결과·소스·config·checkpoint는 수정하지 않았다. 새 결과 묶음은 `src/results/20261104_na_sfl_all_methods_comparison/`다.

## 정확도와 완료 시간

| 방법 | 최종 Test | 최고 Test | 마지막10round 평균 | 학습 누적 wall | Server updates |
|---|---:|---:|---:|---|---:|
| SplitFedV2 | 74.02% | 75.20% (82R) | 72.63% | 7시간28분44초 | 24000 |
| SplitFedV2 + Concat | 76.13% | 76.94% (68R) | 73.52% | 7시간27분48초 | 23161 |
| NA-SFLv1 | 69.47% | 73.77% (92R) | 70.01% | 4시간55분48초 | 24000 |
| NA-SFLv2 | 66.72% | 76.08% (93R) | 72.74% | 4시간55분42초 | 22071 |
| NA-SFLv3 | 57.46% | 62.83% (99R) | 57.54% | 3시간15분45초 | 24000 |
| NA-SFLv4 | 57.67% | 58.82% (83R) | 54.29% | 3시간14분23초 | 24000 |

학습 누적 wall은 초기 모델 배포부터 마지막100round 평가까지이며 실제 학습·Mininet TCP·FedAvg·평가를 포함한다. 초기 Python/GPU/Mininet 준비 및 최종 저장/plot/manifest 후처리는 제외한다. 최고 정확도는 지표상의 최고 평가값이며 별도 best checkpoint는 보관하지 않는다. 마지막10round 평균은91~100round 원시 정확도의 산술평균이다. 표의 소수점 두 자리 표시는 half-up 반올림을 사용한다.

## 조건의 공통점과 차이

여섯 조건 모두 CIFAR10/CIFAR-stem ResNet18/cut2, Client10×3000장, Dirichlet α0.1, seed42, B128·마지막56, local epoch1, Adam0.001·wd0.0005, 같은 증강 설정이다. **초기 Client/Server 모델 hash와 데이터·실제 partition hash가 모두 같다.** 각 조건300만 visits·Client24,000updates다. Fast8명 UL/DL100/100Mbps, Slow0/5는20/50Mbps, RTT10ms라는 기준 속도는 같다.

| 방법 | 실제 GPU | 링크 전송률 | Server 처리 | Client 학습 |
|---|---|---|---|---|
| SplitFedV2 | A5000 / GPU0 | 고정 | individual | 전원 Server SD gradient |
| SplitFedV2 + Concat | A5000 / GPU0 | 고정 | Concat, 최대512samples | 전원 Server SD gradient |
| NA-SFLv1 | Quadro RTX5000 / GPU1 | 고정 | individual | Slow0/5 Aux gradient, 전원 Aux 학습 |
| NA-SFLv2 | Quadro RTX5000 / GPU1 | 고정 | Concat, 최대512samples | Slow0/5 Aux gradient, 전원 Aux 학습 |
| NA-SFLv3 | Quadro RTX5000 / GPU1 | round별 ±10% | individual | Fast SD gradient / Slow Prototype gradient |
| NA-SFLv4 | Quadro RTX5000 / GPU1 | round별 ±10% | individual | Fast SD gradient / Slow Prototype gradient |

v3/v4는 Aux 없이 F0.3/B+Adam0.6초 목표를 사용한다. v1/v2는 추가 Aux0.1초 연산 목표가 있으며 bare SplitFedV2는 Aux 경로를 실행하지 않는다. v4는 이전 완료 round Fast residual 기반 Pseudo-SD를 추가한다. v3/v4가 같은 알고리즘에서 단순히 Aux 수만 바꾼 실험은 아니다.

이전 네 조건은 고정 링크·동일 과거 소스27개에서 두 GPU 그룹으로 병렬 실행했다. v3/v4는 후속 소스46개·변동 링크에서 GPU1에만 배정해 순차 실행했다. 같은 seed라도 실제 FCFS 도착 순서는 달라질 수 있다. **따라서 전체 표의 시간 차이를 알고리즘만의 속도 향상으로 해석하거나, 정확도 차이를 네트워크 변동 하나의 영향으로 단정할 수 없다.**

## 공통 목표70%까지의 시간

원시 round 지표에서 동일70% 기준을 사후 적용했다. 첫 평가 crossing 기준이며 이후70% 유지 여부를 요구하지 않는다. 일시적인 최고값과 안정적인 수렴은 구분한다.

| 방법 | 최초70% Round | 누적 wall |
|---|---:|---|
| SplitFedV2 | 37 | 2시간45분04초 |
| SplitFedV2 + Concat | 46 | 3시간25분11초 |
| NA-SFLv1 | 64 | 3시간08분34초 |
| NA-SFLv2 | 58 | 2시간50분42초 |
| NA-SFLv3 | — | 미도달 |
| NA-SFLv4 | — | 미도달 |

v3/v4는100round 총 시간이 짧아도70%에 도달하지 못했으므로70% TTA 개선을 입증한 결과가 아니다. GPU가 다른 SplitFedV2와 NA 계열의 TTA 역시 관측값으로만 비교한다.

## 관측한 차이

- 전체 최종/최고 정확도는 SplitFedV2+Concat이76.13/76.94%로 가장 높다. 마지막10round 평균도73.52%로 가장 높다.
- NA 계열에서는 v2가 마지막10round 평균72.74%로 v1의70.01%보다 높고,70% 최초 도달도2시간50분42초로 v1의3시간08분34초보다 빠르다. 반면 최종 한 round는 v2가66.72%로 더 낮다. v2는91~100round 동안66.72~76.08%처럼 변동하므로 최종 한 점만으로 수렴을 판단하기 어렵다.
- v3/v4는 각각 약3시간15분에 끝났지만 마지막10round 평균57.54/54.29%로 v1/v2보다 낮다. 이번 단일 seed에서는 Prototype/Pseudo-SD 계열의 정확도 손실이 컸고 v4가 v3보다 개선됐다고 보기 어렵다. 구체적인 원인은 이번 집계에서 검증하지 않았다.
- Concat의 관측 시간 절감은 SplitFedV2에서55.894초(약0.21%), NA에서6.259초(약0.04%)로 작다. Server update는 각각24,000→23,161,24,000→22,071회로 줄었으나 전체 wall 감소는 작았다. 최종값만 보면 NA v2가 불리하지만 최고값·마지막10round 평균은 v1보다 높아 지표를 함께 봐야 한다.

## 그래프와 원시 근거

[정확도와 시간 비교 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0867)

얇은 선은 round별 정확도, 굵은 선은 최근10round 이동평균이다. 점선은 고정 링크, 실선은 round별 ±10% 링크다. 오른쪽은 각 실행의 누적 실제 시간을 그대로 썼으며 GPU 시간 보정은 하지 않았다.

[완료 시간과 마지막10round 평균 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0868)

- [비교 CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0869) · [round 곡선 CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0870)
- [설정·공통 hash·각 목표 crossing·입력 hash — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0871)
- [정확도 PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0872) · [시간/정확도 PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0873)
- [기존 고정 링크 네 조건 완료 결과](../../11-01/02-na-sfl-dual-gpu/README.md) · [변동 링크 v3/v4 완료 결과](../../11-03/01-na-sfl-v3-v4-gpu1/README.md)

각 실행의 summary/config/environment/round_metrics/partition5개씩30개 파일을 원래 manifest hash와 대조했다. 실행 묶음 comparison CSV2개까지 포함한 입력32개는 분석 전후 SHA-256이 같다. 각100round 연속성·3만장/round·240 Client updates/round·Server updates 합·최종/최고 정확도·마지막 평가 누적 시간 및 공통 초기값·분할을 교차 확인했다. 결과 산출물 hash와 입력32개 목록은 [분석 manifest — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0874)에 보관한다.
