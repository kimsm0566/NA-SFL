# VGG5에서 v6 시간 이득 감소와 최대 큐의 긴 서비스 작업

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


2026-11-12 사용자 후속 질문에 대해 기존 완료 로그와 소스만 CPU로 조회했다. 새 학습·모델 평가·GPU 프로파일링·활성 소스 변경은 없다. [수치·원시 입력8파일 SHA·검증 JSON — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1469).

## 최대 큐 그림의 맨 위 C43/B3

대상은 α=.5 NA-SFLv6 R17의 C43 세 번째 배치(원시 job ID `[17,43,2]`, B128)다. [해당 최대 큐 그림 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1470)에서 회색은 수신 후 대기, 파랑은 실제 Server 서비스 구간이다.

| 항목 | 대상 C43/B3 | 전체 Fast SD_JOB 평균 |
| --- | ---: | ---: |
| Server 서비스 구간 | 193.584ms | 24.195ms |
| Forward CUDA Event 구간 | 7.083ms | 5.634ms |
| Backward CUDA Event 구간 | 151.795ms | 7.530ms |
| Adam CUDA Event 구간 | 1.784ms | 1.008ms |

대상 서비스는 R17의18.994925~19.188508초다. 수신→서비스 대기는 별도로19.863ms이며, Server padding은 약0.000934ms다. F/B/Adam 외 서비스 잔차32.922ms에는 Prototype 생성(Event8.402ms), 유한성 검사·gradient 준비·메모리 누적·호스트 처리 등이 들어가며 항목별 전용 타이머는 없다.

대상은 전체32,800Jobs에서 서비스 길이 **내림차순5번째**다. 같은 C43의 R17 B1/B2/B4 서비스는 각각26.071/30.744/27.351ms였으므로 C43가 항상 느리다는 관측은 아니다. 긴 서비스 동안 후속 payload가 도착하며 최대5개 대기가 발생한 실제 순간을 그림으로 골랐다. 최대 큐 스냅샷은 평균적 처리 장면을 대표하지 않는다.

같은 시각 다른 stream의 C73/B4는 Client Backward~Step 호스트 구간이19.008945~19.179801초(170.857ms)였지만, Client Backward Event는5.680ms, Adam Event는4.906ms다. 복수 작업의 지연이 겹친 관측이며, 특정 배치의 계산량 증가만으로 설명할 근거는 부족하다.

`utils/sflv2.py`의 `_timed`는 Python operation 전후에 CUDA Event를 기록하고 끝 Event를 synchronize한다. 이 값은 두 Event 사이의 경과시간이며 **커널별 active time의 합계가 아니다**. 공유 GPU의 다른 작업과 CPU 스케줄링·커널 launch 간격 등의 기여를 구분할 trace는 없다. 따라서 Backward 구간이151.795ms로 늘어난 것은 확인됐지만, 원인을 특정 커널·외부 작업·GC·GPU 경합 중 하나로 확정하지 않는다.

## ResNet18과 VGG5의 시간 이득 차이

동일 GPU0의 과거 FLOPs/FLOPS·변동 링크 재실험에서 ResNet18 SplitFedV2는248.230초/R, 원래 v6(Prototype+SD10%, W2)는73.805초/R였다. 별도 SD100% ablation 결과와 구분했다. α=.5 VGG5의 동일 첫64R은26.007/26.174초다.

| 항목 | 과거 ResNet18 | 이번 VGG5 |
| --- | ---: | ---: |
| Client 수 / Client당 표본 | 10 / 3,000 | 100 / 500 |
| Client당 배치 수 | 24 | 4 |
| 전체 visits / Jobs 매 R | 30,000 / 240 | 50,000 / 400 |
| 샘플당 경계 SD shape | 128×16×16 | 64×8×8 |
| B128 FP32 SD payload | 16MiB | 2MiB |
| 분포 | Dirichlet α=.1 | 이번 그림 α=.5 (VGG5 α=.1도 별도 완료) |

경계 activation 크기는8배, Client당 표본은6배 작아졌다. 전체 SD를 보낼 때 Client당 순수 float payload는393,216,000→8,192,000bytes로48배 작다. UL20Mbps의 payload 직렬화 이론값도 한 Client 한 R당157.286→3.277초로 줄어든다. 이는 헤더·전파·TCP·gradient·연산·겹침을 제외한 이론값이며 실제 라운드 시간 예측이 아니다. 과거 큰 Slow 통신 병목을 줄였던 절대 이득의 여지가 크게 작아진다.

동시에 전체 이미지 전처리 방문은30k→50k, 논리 Client worker는10→100, Jobs는240→400으로 늘었다. 현재와 당시 학습기는 모두 `num_workers=0` loader의 `next(iterator)` 전체를 하나의 `augmentation_lock`으로 보호한다. 같은 물리 GPU에서 Client/Server 작업도 공유한다. 작은 모델에서 공통 입력 준비·락 대기·스레드/동기화 비용이 드러나는 설명이 유력하나, 각 비용의 직접 계측은 없다. W2는 두 입력 배치를 먼저 준비한 뒤 두 Forward를 시작하는 구현이라는 점도 확인했다.

VGG5 α=.5 첫64R의 관측상 Slow 배치당 UL은0.881→0.203초로 줄었지만, Fast 전체 SD 경로는 남고 v6 Server 서비스 합은4.791→9.420초/R였다. 마지막 Client는 SplitFedV2에서64회 모두Slow, v6에서는64회 모두Fast였다. v6 Server 서비스 외 시간은 학습구간의 약64%이며, 최대 큐5개만으로 지속적인 Server 포화라고 판정하지 않는다. 이 비율은 물리 GPU idle이 아니다.

모델·Client 수·Client당/전체 표본·분포가 함께 달라져, 현 결과만으로 각 변수의 인과 기여를 분리할 수 없다. 다음 원인 분리에는 동일 VGG5/전체50k/분포를 유지한10명 대100명 비교와 입력 준비·락 대기·검증/동기화·커널 launch/active 구간의 별도 계측이 필요하다. 이번 조회에서는 실행하지 않았다. 라운드 구간 밖의 누적 로그/저장 비용은 [기존 시간 감사](../03-timing-audit/README.md)와 별도 문제다.

관련 원시 자료:

- [과거 같은 GPU0의 네 조건 비교 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1471) · [당시 원래 v6 정의](../../11-07/09-v6-sd10-retest/README.md)
- [모델 경계·FLOPs 구조표](../../11-06/04-hasfl-flops-simulation/README.md) (구조만 인용, 시뮬레이션 시간을 실측으로 사용하지 않음)
- [실제100명 라운드/큐 그림 네 개와 선정 범위](../04-round-queue-comparison/README.md)
- [입력 준비 락의 동결 코드 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1472)
- [Event 타이머의 동결 코드 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1473)
