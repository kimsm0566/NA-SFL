# VGG5 설정 연산 성능비와 GPU 간 시간 재현 범위

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


2026-11-12 기존 α=.5·VGG5/cut2·100×500·seed42 완료 로그를 조회했다. 두 방법 모두 첫64R가 범위다. 새 학습·모델 연산·GPU benchmark·활성 소스 변경은 없다.

## 설정 성능비

두 방법 모두 Server20TFLOPS다. Client100명의 실제 추첨값은1.016713~1.997034TFLOPS, 평균1.501292TFLOPS다. Server는 Client 한 명 대비 설정상10.014853~19.671226배, 평균 Client 대비13.321861배다. Fast/Slow 네트워크 분류와 Client 연산 성능 추첨은 독립이다.

이는 FLOPs/FLOPS 시간 모델의 설정값이며 실제 장치 처리량을 측정한 값이 아니다. Client와 Server의 모델 부분·Job별 연산량도 달라 이 비율을 전체 Job 지연시간 비율로 해석하지 않는다.

## 고정 시간이 아닌 목표 시간 하한

`pace_phase`는 해당 CUDA 작업 동기화 뒤 `max(0, target - elapsed)`만 기다린다. 실제 처리가 목표보다 오래 걸리면 overrun을 보존한다. 설정에 기록된 정책도 `max(actual phase wall, FLOPs/FLOPS target)`다.

| 방법 / 구간 | 평균 목표 ms | padding 전 실측 구간 ms | 목표 초과 비율 |
| --- | ---: | ---: | ---: |
| SplitFedV2 Client Forward | 1.009704 | 6.017768 | 100% |
| NA-SFLv6 Client Forward | 1.009704 | 6.174595 | 100% |
| SplitFedV2 Client Backward | 2.019597 | 11.405154 | 100% |
| NA-SFLv6 Client Backward | 2.019502 | 14.040152 | 100% |
| SplitFedV2 Server 서비스 | 0.094309 | 11.974741 | 100% |
| NA-SFLv6 Server 서비스 | 0.083675 | 23.546924 | 100% |

방법별25,600Jobs다. 위 세 종류의 구간은 조회한 모든 Job에서 목표를 초과했다. 기록된 padding 평균은 약0.0009~0.0014ms로, 거의 기다리지 않는 경로의 타이머 비용 규모다. 느린 장치 성능을 맞추기 위한 유효한 대기시간으로 해석하지 않는다.

실측은 구현의 wall span이다. 입력/모델 검사·CUDA 연산과 동기화·공유 GPU/호스트 실행 지연 등이 들어 있으며, 순수 GPU kernel active time 합이나 TFLOPS 실측이 아니다. 증강·배치 읽기 등 phase 밖 비용도 별도로 존재한다.

## 다른 GPU에서 같은 결과를 보장하지 않음

현재 목표 설정은 실제 실행 지연을 지배하지 못한다. GPU·CPU·runtime·자원 경합이 바뀌면 round 시간·도착 순서·큐 점유가 달라질 수 있다. 같은 seed여도 live FCFS 공유 Server의 업데이트 순서가 바뀌면 정확도도 달라질 수 있다.

실제 phase가 목표보다 충분히 빠를 때 보충 대기가 GPU 속도 차이를 줄일 수 있다. 그래도 CPU 입력 준비·네트워크 변동·스케줄링·부동소수점 동작까지 동일해진다는 보장은 없다. 현재 VGG5 조회 기록은 실제 phase가 목표보다 빠르다는 전제를 충족하지 않는다. 하드웨어 독립적인 가상 이벤트 시간 분석과 실제 GPU 학습 결과는 범위가 다르다.

## 13.3배와 동시 배치 수, 같은 범위의 연산 비교

13.3배는 가정한 단일 Client 대비 연산 처리능력 비율이다. 같은 연산량·효율을 가정하면 Client가 한 작업을 처리하는 시간에 Server가 약13개를 순차 처리할 수 있다는 뜻이며, 동시13개 처리 구현을 뜻하지 않는다. 실제 두 방법은 `server_policy=individual`이고 조회한 모든 Server batch가 Job1개였다. 논리 Client100명과 공유 Server가 같은 물리 A5000에서 실행되며, Server전용20TFLOPS 장치와 Client전용1~2TFLOPS 장치가 각각 존재하는 배치는 아니다.

앞선 Client Forward6.17ms와 Server 서비스23.55ms 표는 구간별 목표/실측 대조였다. Client와 Server 전체 작업량을 비교할 때는 범위를 맞춰야 한다.

| 비교 범위 / Job당 평균 | SplitFedV2 Client | SplitFedV2 Server | v6 Client | v6 Server |
| --- | ---: | ---: | ---: | ---: |
| F/B/Adam CUDA Event 구간 합 | 12.897ms | 7.422ms | 14.022ms | 12.945ms |
| Client F+B 관련 wall 합 / Server 전체 서비스 wall | 17.423ms | 11.977ms | 20.215ms | 23.549ms |

Client wall 합은 배치 로더·통신·gradient 대기를 제외한 로컬 F/B 관련 구간이며, Server 전체 서비스는 검증·Prototype 생성·메모리 갱신 등을 포함한다. 따라서 두 번째 행도 동일한 함수 집합의 비용이라고 해석하지 않는다. W2 Client Adam은 두 배치당1회이므로 per-job 평균에는 이 빈도가 반영돼 있다. CUDA Event 구간 합은 독점적인 kernel active time 합이 아니다.

v6 Server의 Prototype 생성 Event 평균은 별도로2.436ms다. 나머지 서비스에는 유한성 검사(`.item()` 동기화), loss/gradient 준비, 메모리 처리와 호스트 실행 지연 등이 포함되며 함수별 기여는 미측정이다. v6의 SD/Prototype 두 분기 연산도 bare SplitFedV2 Server와 다르다.

목표식은 주요 모델 FLOPs·근사 BW/Adam을 설정 TFLOPS로 나눈 값이다. loss/정렬·복사·할당·커널 launch·검사·동기화 등 제외 비용과 작은 작업의 낮은 실효 처리량이 실측에 반영될 수 있어, 특히0.084ms처럼 짧은 목표와 실제 wall의 차이가 커진다. 각 항목이 차이의 몇%인지는 아직 직접 프로파일링하지 않았다.

- [전체 수치·입력7파일 SHA·검증 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1474)
- [읽기 전용 집계 script — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1475)
- [동결된 시간 보충 구현 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1476)
- [동결된 FLOPs 시간식 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1477)

재현은 기존 컨테이너 `/workspace/HSFL/src`에서 `python results/20261112_compute_target_audit/audit_targets.py`다. 기존 설정·로그를 읽어 분석 JSON만 생성하며 입력 SHA 전후 불변을 확인한다.
