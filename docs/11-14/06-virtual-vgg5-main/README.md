# VGG5 SplitFedV2·NA-SFLv6 가상 시간 본학습

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


작성일: 2026-11-14 (Asia/Seoul)

**2026-11-14 완료 결과 추가:** 두 학습은 최고 Test30회 연속 미개선으로 정상 종료했다. SplitFedV2 255R/최고77.75%·최종76.93%, NA-SFLv6 393R/77.39%·75.82%다. 아래 시작 당시 상태와 자동 생성 예정 경로는 실행 이력이다. 새 [완료 비교·22개 그림·검증](../08-virtual-vgg5-comparison/README.md)을 우선한다. 원래 부모는 별도 합본 보고 중일 수 있으며, 학습 완료는 각 방법의 `status.json`/`summary.json`으로 확인했다.

사용자 지시로 2026-11-14 11:07:43 KST에 GPU0 본학습을 시작했다. **SplitFedV2 → NA-SFLv6를 fresh 순차 실행**한다. 현재 실행 여부·종료 이유는 [관리 상태 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1578)가 권위이며, 시작 기록을 두 방법의 완료 결과로 해석하지 않는다.

## 조건과 종료

학습 소스는 [실제 GPU 학습+가상 시스템 시간 구현](../05-virtual-time-learning/README.md)의 검증된 사본을 그대로 공유한다. 제어67개와 동일 조건 두 방법 각2R 검증을 재사용하며 이번 실행을 위해 학습 코드를 바꾸지 않았다. [사전 검사 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1579)는 검증본과 설정이 같음을 확인했다. 차이는 출력 경로·최대 라운드·종료 예산뿐이다.

- 모델: FedOptima 정렬 VGG5, cut2, 582,346 parameters; CIFAR-10·100명×500장·B128(마지막116), Dirichlet α=.5·seed42.
- 실제 Client/Server 학습·평가·FedAvg는 GPU0 A5000에서 실행한다. Adam .001·weight decay .0005, 기존 증강/BN/Proto/W2 정책과 cuDNN OFF를 유지한다. GPU1은 사용하지 않는다.
- 가상 시간: Server20TFLOPS·Client1~2TFLOPS, time_scale1. 실제 GPU wall은 별도이며 8192배 대기·sleep·Mininet은 없다. A5000 실측 속도 정규화 작업을 재개한 것이 아니다.
- Client 링크: UL Uniform[75,80]Mbps·DL Uniform[360,380]Mbps. seed42·방향별 독립·Client별 고정이며 두 방법/전 라운드가 공유한다. 학습/집계는 동일 서버이고 모델 전송/FedAvg를 유지한다.
- 각 방법은 **공식 Test 최고정확도 30회 연속 strict 갱신 없음** 또는 **실제 25,200초(7시간)**에 종료한다. 동률은 미개선이며 갱신하면0으로 리셋한다. 정확도75% 목표 종료는 비활성이다. `rounds=100000`은 별도 실용 종료 조건이 아닌 상한이다.
- 실제 예산은 데이터·모델 초기화 뒤 첫 평가 직전부터 계산하며 라운드 준비/학습/집계/평가를 포함한다. 종료 후 그림·감사 시간은 제외한다. 예산이 라운드 도중 끝나면 미완료 tail을 정확도와 Queue 최대에서 제외하고 부분 실행으로 표시한다.
- **현재 실행기는 checkpoint 저장·재개를 지원하지 않는다.** 이번 실행은 정확도·작업·시간·Queue 기록과 그림을 저장하며 최종 모델 파일은 저장하지 않는다.

실험은 논문의 FLOPs/FLOPS·bytes/rate 시간 모델에 따른 실제 학습 결합이며, 저자 공개 코드의 완전 재현으로 주장하지 않는다. 가상 Queue는 수신 완료→서비스 시작의 대기이며 실제 GPU 대기열과 구분한다. 2R 검증에서 지속적 Queue 혼잡은 관측되지 않았고 이번에도 혼잡을 만들기 위한 조건 변경은 하지 않았다.

## 실행과 보호

[관리 코드 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1580)는 SplitFedV2 종료 후 보존 검사를 통과했을 때만 NA-SFLv6를 시작한다. 각 child 직전 GPU0에 compute process 없음·사용률0%·메모리80% 이상 여유를 확인하며 busy이면 즉시 실패하고 외부 작업을 기다리지 않는다. 실제 오류가 나면 후속 실행을 차단한다. 활성 소스/관리 코드/입력을 수정하거나 중복 실행하지 않는다.

현재 관리 PID는 container1823291/host3263845이며 첫 SplitFedV2 child는 container1823318/host3263940이다. 시작 시 물리 GPU0 UUID `GPU-7d535c37-129f-638e-71e0-06eeae4751f5`에서 child CUDA process를 확인했다. [시작 확인 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1581)과 [GPU 관측 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1582)에 실제 진행 증거를 보존한다.

사전 검사는 학습 source664·기존 관리4·canonical114·기존 모델/registry19항목 SHA를 확인했다. 이번 관리 파일은 [별도 SHA — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1583)로 고정했다. 첫 관리 실행은 JSON 객체 저장 순서에 따른 바이트 SHA 차이로 CUDA 학습 전에 중단됐다. `launch_attempt01/`에 실패 이력을 보존했고 새 관리 JSON 저장은 `sort_keys=True`로 고정했다. 원래 학습 코드는 변경하지 않았다.

루트 디스크 가용 공간이0이어서 재다운로드 가능한 사용자 pip 캐시 약275MiB만 비웠다. 기존 실험/모델은 삭제하지 않았다. 새 결과는 여유 약1.5TB인 `/mnt/data`에 저장한다. 표준 프로젝트 결과 경로는 실제 디렉터리를 가리키는 symlink다.

```
프로젝트 경로: /home/sunmin/HSFL/src/results/20261114_virtual_vgg5_main_gpu0/
실제 저장 경로: /mnt/data/sunmin/HSFL/src/results/20261114_virtual_vgg5_main_gpu0/
컨테이너 경로: /workspace/HSFL/src/results/20261114_virtual_vgg5_main_gpu0/
```

기존 `hsfl-keepalive`에 `/dev/sda1`을 `/mnt/data`로 추가 mount했으며 컨테이너/환경을 재생성하지 않았다. 이 mount는 현재 컨테이너 실행 중 유지된다. **컨테이너를 재시작하면 외부 결과 디스크 mount를 다시 확인해야 한다.** 호스트의 실제 디스크 결과는 그대로 보존된다.

이미 실행한 명령은 아래와 같다. 상태 조회를 위해 다시 실행하지 않는다.

```bash
docker exec -d -w /workspace/HSFL/src \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -e CUDA_VISIBLE_DEVICES=GPU-7d535c37-129f-638e-71e0-06eeae4751f5 \
  -e MPLCONFIGDIR=/dev/shm/hsfl_virtual_mpl \
  hsfl-keepalive bash -lc \
  'exec python -u results/20261114_virtual_vgg5_main_gpu0/launch.py > results/20261114_virtual_vgg5_main_gpu0/supervisor_attempt02.log 2>&1'
```

## 기록과 종료 후 네 종류 그림

각 방법의 `main/<method>/rounds.jsonl`에 공식 정확도·가상 학습/FedAvg·실제 학습/증강 준비/집계/평가 wall·Queue 평균/비어있지 않은 비율/최대를 저장한다. `jobs.jsonl`은 실제 입력 SHA·방문 ID·payload·version·Server work와 가상 FCFS 시각을 저장한다. `termination.json`이 현재 최고정확도와 미개선 수를 기록한다. 실제 로그는 [SplitFedV2 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1584), [NA-SFLv6 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1585)이며 시작 전 방법의 파일은 아직 없다.

종료 후 각 방법에 공통 표준4종 PNG/PDF와 manifest를 만들고 두 방법의 정확도 그림을 합본으로 만든다. 아래 경로는 **자동 생성 예정**이며 실행 시작 시점에는 아직 없다.

1. 합본 라운드–정확도: [accuracy_vs_round.png — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1586).
2. 합본 시간–정확도: [accuracy_vs_time.png — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1587). 주 시간축은 **누적 가상 학습+FedAvg(모델 전송 포함)**이고 평가/보고는 제외한다. 원시 실제 elapsed는 별도 기록이며 이 가상 축과 혼동하지 않는다.
3. 대표 라운드 타임라인: [SplitFedV2 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1588), [NA-SFLv6 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1589).
4. 최대 대기 Queue 스냅샷: [SplitFedV2 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1590), [NA-SFLv6 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1591).

FedOptima/PiPAR는 같은 가상 학습 adapter가 없어 이번 비교에서 제외한다. 과거 8192배/실제 wall 실험이나 2R 검증을 본학습 결과와 섞지 않는다. 두 방법이 서로 다른 라운드 수에서 멈추면 합본은 각 실제 완료 범위를 그대로 표시한다.
