# FedOptima(origin) 표기와 실제 5시간 수렴성 실험

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


**2026-11-15 결과 확인:** 실제5h상한에838비동기관측·최고66.95%(720회)/최종65.08/last10 64.150%로종료했다. 가상231.3658초로400미도달·origin최고대비+7.96%p/149관측prefix정확일치다. [완료수치·원시/가상시간·합본과네그림](../../11-15/01-gpu-results/README.md)을우선하며아래진행기록은과거이력이다. 추가GPU학습·평가/재개없이조회했다.

2026-11-14, Asia/Seoul. 사용자는 완료된 FedOptima를 **FedOptima(origin)**으로 표시하고 더 긴 수렴 곡선을 요청했다. 가상400초/실제12시간 상한 요청은 후속 **“실제시간으로 한5시간만”** 지시로 변경됐다. 이번 실행은 **실제18,000초(5시간)** 또는 가상400초 도달 시 종료하며 **30회 미개선 종료를 끈다**. 공통 환경의 기본 종료 설정은 바꾸지 않았다.

## 현재 상태

독립 [실험 묶음 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1696)의 [status.json — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1697)이 권위다. GPU0에서 짧은 실학습 Smoke를 먼저 실행하고, 초기 정확도·loss·증강 입력·가상 사건 시각의 원래 실행과 동일성을 확인한 뒤 fresh 본학습을 자동 시작한다. 준비나 Smoke 시작을 본학습 완료로 해석하지 않는다. GPU1의 다른 실험은 그대로 유지한다.

**22:15:31 KST 본학습 시작 확인:** 관리자1825597/본학습 child1825634, 물리GPU0 CUDA PID4086448이다. Smoke는3관측/1,200 local Jobs·가상0.712202668초에서 종료했고 원래 prefix의 정확도·loss·입력SHA·가상시각이 정확히 일치했다. 22:16:44 확인 시 본학습2관측·가상0.467803109초·Test12.36%이며 CUDA/A5000·실제18000초·early stopping OFF를 확인했다. [시작 증거 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1698)를 보존한다. 정상 진행 시 학습 상한은 **11월15일03:16 KST 전후**, 이후 보고 시간이 별도로 필요하다. **현재 본학습 진행 중이며 완료가 아니다.**

기존 결과는 체크포인트가 없어 이어 학습할 수 없으므로 같은 초기값에서 새로 시작한다. 기존 keepalive Docker `hsfl-keepalive`의 실제 GPU0 A5000과 연속 비동기 가상 시스템 시계를 사용한다. sleep/8192배/실측GPU 정규화와 체크포인트 저장·재개는 없다.

실제5시간 예산에는 데이터/모델 준비·초기 Test·이후 학습/공식 Test·로깅을 포함한다. CUDA 연산이 끝나면 예산을 협력적으로 확인하며, 종료 후 그래프/보존 검사 시간은 별도다. 미완료 관측의 정확도는 만들지 않고 마지막 평가와 종료 시 가상시각을 구분한다. 가상400초가 먼저라면 **처음으로400초 이상인 정규50k-visits 평가**에서 종료한다. 시계를 늘리거나 전송 중 작업을 임의로 drain하지 않는다.

## 환경과 알고리즘

- FedOptima 정렬 VGG5/cut2·100명×500장·B128/마지막116·Dirichletα=.1·seed42.
- Server20/Client Uniform[1,2]TFLOPS·time_scale1·학습/집계 동일 서버. 가상시간은 모델 교환·집계를 포함하고 평가·보고는 제외한다.
- 일반80명 UL75~80/DL360~380Mbps, 저속20명(ID0,5,…95) UL15~20/DL80~100Mbps. Client·방향별 seed42 고정1회 추출이며 기존 세 방법과 같다. 추가 RTT/jitter/loss0.
- Aux local gradient·Client/Aux 지속 Adam·기존 upload credit1·원본 counter SD sample 선택·Client별 epoch 비동기 집계 유지. 공개 코드의 집계식 d≤4이면.9, 그 외.9/[10(d−4)+1]을 유지하며 논문의 역수식과 다르다는 한계도 같다.
- 공식 Test는50,000 완료 local visits당 관측이다. 전역 round 장벽을 추가하지 않으며 큐는 처리/전송 중을 제외한 scheduler SD sample buffer다.

## 표시 이름과 그래프

기존149관측·최고58.99%·최종57.31%·가상41.026165초 결과를 **FedOptima(origin)**으로 표시한다. 원래 원시 기록·소스·그림은 보존하고 새 보고 그림에 별칭을 적용했다. 이 이름은 프로젝트의 기존 실행을 구분하며 논문 배포 환경 전체 재현을 뜻하지 않는다.

| 기존 결과 보고 | 경로 |
|---|---|
| 라운드/관측–정확도 합본 | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1699) / [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1700) |
| 누적 가상시간–정확도 합본 | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1701) / [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1702) |
| FedOptima(origin) 대표 관측 타임라인 | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1703) / [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1704) |
| FedOptima(origin) 최대 SD 대기 buffer | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1705) / [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1706) |

새 결과는 **FedOptima (5h)**로 표시한다. 종료 시 `main/comparison/`에 기존 SplitFedV2·NA-SFLv6·FedOptima(origin)과 겹친 라운드/가상시간 정확도 PNG/PDF 및0~400초 확대 그림을 만든다. 실제 기록 범위만 그리고400초 도달을 가정하지 않는다. 새 타임라인/최대 큐와 표준4종은 `main/fedoptima/standard_plots/`에 PNG/PDF·manifest로 저장한다. PiPAR는 같은 가상 어댑터가 없어 제외한다.

## 검증과 보존

[모델 없는 제어 검사 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1707) **15개 통과**: 5시간 경계, 미개선/정확도 목표 종료 OFF, 가상400초 경계와 실제시간 종료 우선, 비유한/비양수 목표 거절, 공통 환경·CUDA 학습 메서드·가상 자원 처리 보존을 확인했다. 첫 검사에서 CLI `-inf` 표기로1개 실패한 것은 `--target-virtual-s=-inf`로 고쳤고 학습 코드는 바뀌지 않았다.

새 source669개 중 **668개는 원본과 바이트 동일**하다. `utils/fedoptima_virtual_train.py` 한 파일에 선택형 종료 조건·실제 예산 범위·표시 이름만 추가했다. 실제 Client/Aux/Server 학습, counter 선택, 집계, 가상 자원 시계는 유지한다. [source delta — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1708), [source SHA — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1709), [관리자 SHA — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1710), [실행 전 검사 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1711)를 남겼다.

관리자는 원래 source669/관리13/복구5·복구 전816파일·이전source664·canonical114·기존 모델/registry19개와 원래 원시/그림92파일의 보존을 시작/Smoke 후/완료 후 검사한다. Smoke와 본학습의 첫149관측까지 겹치는 실제 기록도 대조한다.

실제 저장 위치는 `/mnt/data/sunmin/HSFL/src/results/20261114_fedoptima_5h_gpu0`이며 표준 프로젝트 경로는 symlink다. 루트 디스크 잔여 공간을 소비하지 않는다. 활성 source/관리/설정 수정·중복 실행 금지다.
