# A5000 서버 처리시간 반복 측정

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


작성일: 2026-11-14 (Asia/Seoul).

사용자가 A5000 실측 기반 속도 모사는 중지한 뒤, **0.1ms 목표와 10ms 실측 차이 및 반복 분포를 확인하기 위한 측정만** 새로 요청했다. GPU0 서버 단독 측정은 완료했으며 Client 속도 모사·본학습·네트워크 설정 적용은 재개하지 않았다.

## 직접 측정한 결과

기존 `hsfl-keepalive`에서 물리 GPU0 A5000(`GPU-7d535c37-129f-638e-71e0-06eeae4751f5`)를 사용했다. idle/프로세스 없음/80% 이상 여유를 확인하고 실제 CUDA 모델·입력을 사용했다. Nov13 동결 소스의 FedOptima 정렬 VGG5/cut2, FP32/TF32 OFF/cuDNN OFF, Adam0.001/wd.0005와 원래 loss·BN·Prototype 처리를 유지했다. CPU thread는 기존과 같이2개다. GPU1은 사용하지 않았다.

각 조건은 새 임시 Server 모델에서 첫 호출1회, 준비10회, 측정100회다. B128/B116, v6 full SD의 클래스1/5/10개와 Hybrid의1~10개, SplitFedV2 full SD를 합쳐 **28조건·준비 후2,800회**를 측정했다. 합성 cut feature `[B,64,8,8]`와 균등 클래스 label을 고정 seed로 만들었다. 입력·패킷 생성은 시간 구간 밖이다. 초기 호출 후 v6 feature memory를 마감/다음 round로 넘겨 준비 후 측정에서는 이전 Prototype을 사용하는 경로를 실행했다. 같은 프로세스에서 조건별 새 모델을 만들었으므로 각 첫 호출은 독립 CUDA 프로세스의 cold start가 아니다.

아래는 B128·10개 클래스 조건이다. 단위는ms이며 범위는 준비 후100회의 실제 최솟값~최댓값이다.

| Server 작업 | 20TFLOPS 목표 | 실제 평균 | 실제 범위 | F/B/Adam Event 합 평균 | 작업량/실제시간 유효 TFLOPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| SplitFedV2 full SD | 0.111883 | 6.333810 | 6.116321~6.969336 | 5.201304 | 0.353289 |
| NA-SFLv6 full SD | 0.120593 | 10.251859 | 10.073432~10.780824 | 7.565844 | 0.235261 |
| NA-SFLv6 Hybrid SD10%+Prototype | 0.020427 | 6.010056 | 5.877726~6.516082 | 2.872048 | 0.067977 |

28조건의 평균 처리시간은5.370~10.252ms다. **준비 후2,800회 중0.1ms 이하는0회**다. 따라서10ms는 첫 호출 한 번의 이상값으로 설명되지 않는다. 작업량·종류·클래스 수에 따라 시간이 달라지므로 A5000에서 항상10ms로 고정되는 것도 아니다. 측정 loop는 약29.8초이며 모델·데이터·학습 checkpoint를 저장하지 않았다.

## 기존 실제 학습 로그의 분포

padding 전 실제 Server 구간을 다시 읽었다. 아래의 이전 VGG5와 정렬 VGG5는 모델/실행 조건이 달라 알고리즘 성능 비교로 섞지 않는다.

| 원시 실행·범위 | Jobs | 최솟값 | 중앙값 | 평균 | P95 | 최댓값 | 0.1ms 이하 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 이전 VGG5 SplitFedV2 첫64R | 25,600 | 6.501 | 10.881 | 11.975 | 19.093 | 261.129 | 0 |
| 이전 VGG5 NA-SFLv6 첫64R | 25,600 | 6.658 | 22.326 | 23.547 | 36.429 | 499.781 | 0 |
| 정렬 VGG5 NA-SFLv6 완료37R | 14,800 | 5.931 | 11.250 | 11.076 | 14.641 | 122.229 | 0 |

세 범위 모두 전 작업이 공통8192배 등의 시간 배율을 제거한 원래20TFLOPS 목표를 초과했다. 위 수치는 padding 후 서비스 시간과 구분한다. 실패R38 미완료 tail은 포함하지 않았다. 기존 공유GPU/100Client와 이번 Server 단독 실행의 차이는 여러 자원 경합·입력 분포가 함께 바뀐 것이므로 단독 원인별 기여를 뜻하지 않는다.

## TFLOPS 환산의 의미

동일 연산량에 대해 `유효 TFLOPS = 20 × (20TFLOPS 목표시간 / 실제시간)`이다. 예시0.1ms와10ms는 **0.2TFLOPS**다. 실제 SplitFedV2 B128 목표는0.111883ms이고 v6 full SD는Prototype10개를 추가 처리해0.120593ms여서 위 표의 환산값은 각각0.353289/0.235261TFLOPS다.

이는 코드가 추정한 주요 FLOPs를 **전체 처리 구간**으로 나눈 값이다. GPU의 물리적 peak TFLOPS 측정값이나 모든 연산에서의 A5000 속도가 아니다. 목표 FLOPs에는 CE/정렬/메모리 갱신·할당/복사·launch·검사·동기화 등 일부 비용이 제외된다. 실제 구간에는 원래 `process_batch`의 유한성 검사, loss, Prototype 생성·BN·메모리 처리와 stream 완료가 포함된다. 네트워크·Queue 대기·보충 delay는 제외했다. CUDA F/B/Adam Event 합도 CPU launch 간격을 포함할 수 있는 Event 구간이며 순수 kernel active time의 합으로 부르지 않는다.

현재 구현은 `sflv2_fp32`가 cuDNN을 끄고 `.item()` 기반 유한성·label/gradient 검사를 실행한다. 이번 측정은 그 설정을 유지했으며 각 비용을 제거한 가속이나 원인별 기여는 실험하지 않았다. Event 합만으로도5.20/7.57ms여서 이번 조건의 실제 GPU 실행 경로가0.1ms라는 증거는 없다.

## 산출·검증·재현

- [전체2,800회 및 초기/준비308회 CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1545), [28조건 요약 CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1546), [통계 JSON — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1547), [기존 로그 분포 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1548).
- [실제 시간 분포 PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1549) / [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1550), [측정 조건 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1551).
- [측정 소스 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1552), [검증·그림 소스 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1553), [보존 검증 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1554), [독립 재집계·그림 검증 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1555).

원본 소스851파일·보호 모델/registry19항목·역사 입력 SHA 전후 동일,3108개 원시 기록/2800개 측정/28조건·환산식·평균 재집계를 확인했다. 표준 학습 네 그림은 정확도 학습이나 round/Queue 계측이 없는 서버 단독 benchmark에 해당하지 않아 생성하지 않았다. 대신 실제 처리시간 분포만 제공한다. GPU 회귀 suite는 실행하지 않았다.

검증/그림 재생성은 `docker exec -w /workspace/HSFL/src hsfl-keepalive env PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/dev/shm/hsfl_a5000_timing_mpl python results/20261114_a5000_server_timing/report.py`다. GPU 측정 재실행에는 보존된 결과를 덮어쓰지 않는 새 결과 경로와 동일 idle/CUDA 조건이 필요하며 이번 완료 후 자동 재실행하지 않는다.
