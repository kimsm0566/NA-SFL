# HASFL 네트워크·단일 서버 집계와 A5000 실측 기준

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


**후속 사용자 지시로 중지:** A5000 실제시간을 기준으로 Client·Server 속도를 모사하는 작업은 중지했다. 중지 시점까지 새 GPU 계측·모사 실행·학습은 시작하지 않았다. 이후 사용자가 시간 분포 확인을 위한 **측정만** 새로 요청해 [서버 단독 반복 측정](../04-a5000-server-timing/README.md)을 완료했다. 속도 모사는 재개하지 않았다. 아래 실측 기반 방법은 과거 검토 내용이며 자동으로 진행하지 않는다. HASFL 네트워크·단일 서버 집계 조건은 준비 명세로 보존한다.

2026-11-14 사용자 지시: Client 네트워크를 HASFL과 동일한 범위로 하고, 학습 Edge Server와 집계 서버는 같은 서버로 취급한다. A5000의 실제 처리속도를 기준으로 목표시간을 정하는 방법을 검토한다. **이번 작업에서는 새 학습·GPU benchmark·Mininet 실험을 실행하지 않았다.** 기존 failed 결과/동결 실행기를 수정하지 않았다.

[준비 프로필 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1544)은 실행에 적용하지 않은 설정 명세다. 현재 동결 네트워크는 방향별 절대 범위 없이 공통 상대변동률 하나만 지원하므로, 향후 실행 전에 별도 사본에서 UL/DL 범위 지원을 연결해야 한다. 현재 학습 소스에 적용 완료했다고 보고하지 않는다.

## 요청한 네트워크·서버 조건

- Client 업로드 Uniform[75,80]Mbps, 다운로드 Uniform[360,380]Mbps. [HASFL Table I/실험 설정](https://arxiv.org/html/2506.08426v1#S7)에서 가져온다. 기존 Fast100/100·Slow20/50과 추가±10%는 사용하지 않는다. v6의 Proto/SD Client 그룹 자체를 변경하라는 지시는 아니므로 알고리즘 그룹은 유지한다.
- 링크는 Client별 UL/DL 독립1회 추출·실행 내 고정·seed42·방법 간 같은 표를 쓰는 것으로 명세했다. 재추첨 주기는 논문 표에 명시되지 않아 이 부분은 구현 선택이다.
- 별도10ms RTT는 추가하지 않는 것으로 명세했다. 논문 표에 RTT 수치가 없고 payload/rate 지연식을 따르는 구현 선택이며, HASFL이0ms RTT를 명시했다고 주장하지 않는다.
- 학습·집계를 같은 서버에서 수행하므로 별도 Edge↔Fed 서버 링크/네트워크 지연은 넣지 않는다. Client와의 activation/gradient/model 전송, 실제 FedAvg 연산·상태 동기화 비용은 유지하고 기록한다. 기존 native topology도 Client와 단일 Server로 구성돼 있다. 논문의 별도 서버 구조를 단일 서버로 단순화한 연구 조건임을 표시한다.

## 계산0.1ms와 실측10ms가 다른 이유

20TFLOPS는 HASFL에서 가져온 가정 성능이며 실제 A5000의 이 모델 유효 처리량을 측정한 값이 아니다. `FLOPs / 20TFLOPS`는 해당 처리량이 지속된다고 가정한 계산시간이다. 작은 개별 연산의 호출/메모리/동기화 비용, 실제 kernel/backend 효율과 단일GPU의 여러 Client/Server 작업 공유는 이 단순식에 충분히 반영되지 않는다.

현재 `deit_async.py`의 Server phase는 작업 처리 전부터 gradient-ready Event 동기화 완료까지의 wall을 측정한다. 그 안에는 모델 호출·Loss/gradient·검사·동기화가 포함되므로 순수 kernel active time과 다르다. 각 비용의 정확한 기여는 미측정이다. 실제 소스의 `sflv2_fp32()`는 cuDNN disabled/TF32 off를 유지한다. cuDNN 활성화 시 개선량은 미측정이며 이번에 변경하지 않았다.

8192는 실제 A5000 wall이 계산 목표를 넘지 않도록 Client·Server의 목표 전체를 늘린 검증용 상수다. 직접 실측 프로필에서 목표를 정하는 방법과 구분한다. 1R 검증에 성공했지만 장기 실험은 대기 종료 오차로 실패했으므로8192를 최적값·장기 보장값으로 보지 않는다.

## A5000 실측을 기준으로 정하는 방법

Server Full/Hybrid와 실제 full/partial batch, Client Forward/Backward/해당 optimizer를 따로 측정한 프로필을 출발점으로 삼는다. 초기 준비 비용과 steady state, GPU Event와 host wall, 추가 인위적 대기와 통신·큐 대기를 구분한다. 실제100 Client가 GPU를 공유할 때도 목표 안에 들어오는지 확인해야 한다. 측정은 향후 명시적으로 진행할 때만 실행한다. [PyTorch benchmark 안내](https://docs.pytorch.org/tutorials/recipes/recipes/benchmark.html)의 준비·동기화·스레드 조건 고려 원칙을 따른다.

실제 연산량이 Client와Server에서 다르므로 Server 배치가10ms라고 Client 배치를 단순히133ms로 지정하지 않는다. 측정한 연산량당 유효 처리량에 맞춰 Server 기준과 Client1~2:Server20의 상대 성능 목표를 정하고, 각 실제 연산 하한과 공유 자원 경합을 확인한다. 향후 목표 배율은 아직 정하지 않았으며8192를 새 설정에 자동 승계하지 않는다. 동일 서버에서 집계하더라도 실제 집계 연산 시간은0으로 두지 않는다.
