# VGG5·100명 — SplitFedV2 / NA-SFLv6 라운드 타임라인과 최대 큐

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


2026-11-12 사용자 요청으로 기존 완료 로그에서 두 방법의 대표 라운드 타임라인과 최대 대기 큐 스냅샷을 새로 생성했다. 조건은 CIFAR10·VGG5/cut2·100명×500장·B128·Dirichlet α=.5·seed42·GPU0다. 새 학습·모델 평가·GPU 실행은 없으며, 기존 로그와 동결 소스·기존 그림은 변경하지 않았다.

앞선 [시간 분해](../03-timing-audit/README.md)는 동일한 첫64R 평균이었다. **이번 대표 선정과 최대 큐 탐색은 각 완료 실행 전체(SplitFedV2 64R, v6 82R)**가 범위다. 최대값의 관측 길이가 다르며 같은 시간예산 비교로 해석하지 않는다.

| 방법 | 전체 완료 R / Jobs | 대표 R / 학습시간 | 전체 최대 대기 | 최대 R / 스냅샷 시각 | 해당 peak 지속 | 시각의 처리 중 작업 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SplitFedV2 | 64 / 25,600 | R24 / 25.966976초 | 5개 | R64 / 14.436472초 | 7.164347ms | 0개 |
| NA-SFLv6 | 82 / 32,800 | R35 / 26.046437초 | 5개 | R17 / 19.178140초 | 26.274939ms | 1개 |

대표 R은 학습시간 중앙값에 가장 가까운 실제 R이며 동률은 작은 R이다. 각 타임라인에 Client100명과 실제 payload400개의 완전수신 시각, 공유 Server 서비스, 큐 깊이를 표시했다. Fast는 파랑, Slow는 주황이다. v6 Slow의 수신은 Prototype+SD10%를 함께 담은 Hybrid payload 전체 수신 완료다.

기본 큐는 **완전수신→Server 서비스 시작**의 반열린 구간이며 전송 중·처리 중 작업은 제외한다. 내부 enqueue→dequeue FIFO는 실제 기록을 별도 점선으로 표시한다. 스냅샷의 대기 목록은 완전수신 시각 순서이며 내부 FIFO 순서를 주장하지 않는다. 같은 시각의 이벤트를 합쳐 0초짜리 peak를 제외했다. 최대 peak 중 실제 서비스와 겹치는 구간이 있으면 그 구간을 우선하고, 없으면 실제 처리 중0개를 그대로 표시한다. SplitFedV2 그림의 처리 중0개는 당시 Server 서비스 타이머 기준이며 물리 GPU idle을 뜻하지 않는다.

타임라인의 시간 원점은 해당 라운드 학습 시작이며, 이후 FedAvg·모델 재배포·평가는 이 축에 포함하지 않는다. 큐 최대 시각은 대표 R과 다를 수 있다.

| 방법 | 대표 라운드 타임라인 | 최대 대기 큐 스냅샷 |
| --- | --- | --- |
| SplitFedV2 | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1424) · [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1425) | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1426) · [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1427) |
| NA-SFLv6 | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1428) · [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1429) | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1430) · [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1431) |

공통 `na_sfl_standard_plots.py`의 계측 집계·그리기 함수를 재사용하고, 이번 분석 사본에서 완전수신 기준 snapshot과100명 표시 간격만 지정했다. 학습 실행이 아닌 기존 계측의 요청된 두 종류 재출력이므로 새 단독 정확도 곡선은 생성하지 않았다. 정확도는 기존 [분포별 알고리즘 합본](../02-algorithm-comparison/README.md)을 사용한다.

원시6파일의 전후 SHA, 총58,400Jobs의 이벤트 순서와 라운드별100명·50k visits, 중앙값 선정, 별도 이벤트 sweep의 최대5개, 정확한 대기/처리 멤버 일치, PNG/PDF8개 SHA·파일 형식을 검증했다. 네 PNG의 텍스트와 표시 범위도 직접 확인했다.

- [전체 manifest·스냅샷 실제 멤버 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1432)
- [라운드별 큐 계측: SplitFedV2 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1433) · [NA-SFLv6 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1434)
- [요약 CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1435) · [독립 검증 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1436)
- [재현 script — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1437)

기존 컨테이너 `/workspace/HSFL/src`에서 `CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 python results/20261112_vgg5_round_queue_comparison/plot_queue_comparison.py`로 재현한다. 출력은 새 결과 묶음에 한정된다.

## 후속: 평균 큐와 비어 있지 않은 시간

사용자의 목표는 라운드 중 Server 큐에 작업이 꾸준히 남는 조건에서 적체를 빠르게 해소하는 것이다. 최대 큐 순간과 구분하여, **두 방법의 같은 첫64R**에서 완전수신→서비스 시작 큐를 다시 집계했다. 분모는 학습구간이며 이후 FedAvg·평가·라운드 사이 저장/준비 시간은 제외한다. 처리 중·전송 중 작업도 큐에서 제외한다.

| 지표 | SplitFedV2 | NA-SFLv6 |
| --- | ---: | ---: |
| 시간 가중 평균 대기 작업 수(0개인 시간 포함) | 0.095205개 | 0.216653개 |
| 큐가 비어 있지 않은 학습시간 비율 | 9.199238% | 19.658132% |
| 큐가 비어 있는 학습시간 비율 | 90.800762% | 80.341868% |
| 2개 이상 대기하는 학습시간 비율 | 0.296837% | 1.829381% |
| 대기가 있을 때만의 평균 작업 수 | 1.034920개 | 1.102105개 |

시간 가중 평균은 `∫Q(t)dt / T`, 비어 있지 않은 비율은 `∫1[Q(t)>0]dt / T`다. 라운드별 비율을 단순 평균하지 않고 전체 학습시간으로 가중했다. 큐0개여도 Server는 이미 꺼낸 작업을 처리하고 있을 수 있으므로 이 수치를 물리 GPU idle로 해석하지 않는다.

현재 조건은 두 방법 모두 대부분의 시간 큐가 비어 있고, 대기가 생겨도 대체로1개다. 사용자가 의도한 지속적인 Server 적체 조건을 재현한 결과라고 볼 수 없다. v6 전체82R 기준으로도 평균0.215247개·비어 있지 않은 비율19.562958%로 해석은 같다.

별도로 실제 enqueue→dequeue FIFO의 같은64R 평균/비어 있지 않은 비율은 SplitFedV2 0.047383개/4.602183%, v6 0.138986개/12.603826%다. 위 기본 지표와 정의가 다르므로 섞지 않는다.

[JSON — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1438) · [CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1439) · [재현·독립 검증 script — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1440). 원시 Job 구간의 대기시간 합과 구간 합집합으로 적분값·비어 있지 않은 시간을 독립 대조했고 입력 SHA 불변을 확인했다. 기존 컨테이너에서 `python results/20261112_vgg5_round_queue_comparison/summarize_occupancy.py`로 재현한다. 새 학습·성능 측정은 없다.
