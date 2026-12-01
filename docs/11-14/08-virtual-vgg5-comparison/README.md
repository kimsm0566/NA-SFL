# SplitFedV2·NA-SFLv6 본학습 비교

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


작성일: 2026-11-14 (Asia/Seoul)

두 학습은 모두 **최고 공식 Test 정확도 30회 연속 미개선으로 정상 종료**했다. SplitFedV2는255R, NA-SFLv6는393R이며7시간 제한 종료가 아니다. [실행 조건](../06-virtual-vgg5-main/README.md)을 유지한 VGG5/cut2·CIFAR-10·100명×500장·B128·Dirichlet α=.5·seed42의 비교다.

새 결과 묶음은 [20261114_virtual_vgg5_comparison — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1626)이며, 물리 저장은 `/mnt/data/sunmin/HSFL/src/results/20261114_virtual_vgg5_comparison/`이다. 기존 학습 원시로그·소스·그림을 덮어쓰지 않았다. 이번 작업은 완료된 기록의 분석·그림 생성이며 추가 학습/평가/GPU 모델 연산은 없다. GPU1의 별도 Multi-update 실험은 포함하지 않았다.

## 비교 그림

[라운드와 가상 시간에 따른 정확도 비교 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1627)

[합본 PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1628) · [합본 PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1629)

파랑은 SplitFedV2, 주황은 NA-SFLv6다. 옅은 선은 매 공식 평가 정확도, 굵은 선은 **최근10회 평균**이며 별표는 원래 공식 평가의 최고 정확도다. 평균은10번째 평가부터 표시하고 초기9개 평가의 원시 값도 그대로 남겼다. 종료한 방법의 곡선을 이후 시간까지 연장하거나 정확도를 보간하지 않았다.

오른쪽 시간축은 **누적 가상 학습+FedAvg**다. 실제 모델 학습은 CUDA에서 수행했지만 시스템 시간은 Server20/Client1~2TFLOPS 및 HASFL UL75~80/DL360~380Mbps 모델로 계산한다. 모델 전송/FedAvg는 포함하고 평가/보고/초기 모델 다운로드는 제외한다. 실제 GPU 실행 wall과 섞지 않는다. 원시 실제 elapsed와 준비/학습/집계/평가 wall은 별도 CSV·JSON 필드에 보존했다.

표준 네 종류는 모두 PNG/PDF로 제공한다.

| 종류 | SplitFedV2·NA-SFLv6 산출 |
|---|---|
| 라운드–정확도 합본 | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1630) · [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1631) |
| 시간–정확도 합본 | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1632) · [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1633) |
| 대표 라운드 타임라인 | [SplitFedV2 PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1634) · [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1635) / [NA-SFLv6 PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1636) · [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1637) |
| 최대 대기 Queue 스냅샷 | [SplitFedV2 PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1638) · [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1639) / [NA-SFLv6 PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1640) · [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1641) |

타임라인/Queue는 기존 실행기가 공통 `render_standard_four`로 생성한 원본과 바이트·SHA가 동일한 사본이다. 원본의 내부 단독 정확도 그림도 보존하지만 사용자 비교는 위 합본으로 제공한다. 대표 라운드는 학습시간 중앙값과 가장 가까운 실제 round, 동률은 작은 번호이며 SplitFedV2 R1·NA-SFLv6 R6이다. 최대 대기 큐는 전체 실행에서 각각6/5개(R1)다. 완전수신→서비스 시작 구간만 세고 처리 중/전송 중은 제외한다.

## 결과와 해석

| 항목 | SplitFedV2 | NA-SFLv6 |
|---|---:|---:|
| 완료 라운드 | 255 | 393 |
| 최고 공식 정확도 | **77.75% (R225)** | 77.39% (R363) |
| 최종 공식 정확도 | **76.93%** | 75.82% |
| 마지막10회 평균 | 75.328% | **76.539%** |
| 평균 가상 학습/R | 1.069547초 | 0.968906초 |
| 평균 가상 학습+FedAvg/R | 1.079744초 | **0.979103초** |
| 종료까지 누적 가상 학습+FedAvg | 275.334705초 | 384.787326초 |
| 75% 첫 단일 평가 도달 | **R114 / 123.090809초** | R172 / 168.405652초 |
| 실제 학습 wall/R (CPU 준비 포함) | 19.712734초 | 20.848664초 |
| 원시 실제 전체 실행 wall | 5,494.324690초 | 8,914.929918초 |
| 시간 가중 평균 대기 작업 수 | 0.020233592 | 0.015299979 |
| 대기 큐가 비어있지 않은 시간 | 1.081153% | 0.934222% |
| 최대 대기 작업 수 | 6 | 5 |
| 가상 Server busy | 4.086594% | 4.006118% |

NA-SFLv6의 라운드당 가상 학습+FedAvg는 약9.32% 짧다. 이번 seed에서는 75% 첫 단일 평가 도달까지 필요한 라운드가 더 많아 시간도 더 길다. 이 도달 수치는 원래 공식 정확도의 첫 교차이며, 최근10회 평균 도달 조건과 다르다. 최고 정확도는 SplitFedV2가0.36%p 높고 마지막10회 평균은 NA-SFLv6가1.211%p 높으므로 두 지표를 구분한다. 단일 seed 결과로 다른 seed의 우열을 주장하지 않는다.

전체 실행에서도 큐 비어있지 않은 비율이 약1%이므로 지속적 서버 Queue 혼잡 조건은 아니다. Server busy/idle도 가상 서비스 시간의 비율이며 물리 GPU 사용률이 아니다. 원시 실제 전체 wall은 모델/데이터 초기화, 증강 준비, GPU 학습, 실제 FedAvg, 평가, 라운드 로그 및 방법별 표준 그림 생성을 포함한다. 부모 관리자의 추가 감사/합본 보고 시간은 이 방법별 원시 wall에 포함하지 않는다. 체크포인트 저장·재개는 지원하지 않아 최종 모델 파일은 없다.

FedOptima/PiPAR는 같은 가상 학습 adapter가 없어 제외했다. 과거8192배 실험·다른 VGG5·GPU1 Multi-update 결과를 섞지 않았다.

## 검증과 보존

### 후속 확인: SD10%와 Slow의 의미

사용자 후속 질문으로393R 전체 전송 기록을 다시 확인했다. [SD·네트워크 감사 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1642)는 PASS다. SD10% 적용 대상은 Client ID0,5,…,95의 고정20명이며, 네트워크 속도 하위20%에서 선택한 것이 아니다. 이20명의31,440개 Job 모두 B128→SD13개, B116→SD12개를 사용했고 총3,930,000개 입력에서400,860개 SD를 선택했다. 배치별 올림으로 전체 표본 비율은10.2%다. 이외80명은125,760개 Job 모두 전체 SD를 전송했다. Hybrid는 선택 SD에 클래스별 Prototype·메타데이터를 더 전송하므로 전체 payload가 원래의10%라는 뜻은 아니다.

**이번 실험은 네트워크가 뚜렷하게 느린 그룹을 따로 만들지 않았다.** 전원 UL Uniform[75,80]Mbps·DL Uniform[360,380]Mbps를 독립 추출해 seed42로 Client별 고정했다. Slow 역할20명의 실현 평균 UL/DL은77.750636/369.621818Mbps, 나머지80명은77.413086/369.402761Mbps다. 따라서 그림/설정의 Slow는 기존의 Hybrid 학습 역할 이름이며 실제 낮은 대역폭을 뜻하지 않는다. 이 결과를 저속 네트워크20명 조건의 검증으로 해석하면 안 된다. 기존 라운드·전송·그림 원본은 변경하지 않았다.

[verification.json — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1643)은648R·259,200Jobs·32,400,000visits 검사 PASS다. 두 방법의 초기 모델·분할·compute·링크·학습 source manifest가 같고, 공통255R/102,000Jobs의 실제 증강 입력 SHA가 같다. 각 round의50,000개 방문 ID·400개 Job·모델 version·payload bytes·Server work·FCFS 순서/서비스 구간과 Queue 면적/비어있지 않은 시간을 재구성했다. 대표 라운드 선택과 최대 큐의 양의 지속시간·실제 대기/처리 멤버도 확인했다.

학습 source664파일 SHA와26개 기존 원시/메타데이터의 분석 전후 SHA가 일치한다. 기존 표준16개와 새 비교6개, 총22개 PNG/PDF를 hash 및 파일 형식으로 검사했고 합본 PNG는 시각적으로 확인했다. [네 종류 경로 인덱스 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1644), [원시 SHA — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1645), [그림 manifest — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1646), [분석 소스 SHA — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1647)를 제공한다.

원래 관리자는 분석 시점에 `reporting`이며, `render_comparison`이 공통 round마다 전체 Job 파일을 반복 읽는 코드임을 확인했다. 완료된 두 방법의 `status.json`/`summary.json`은 모두 `completed`다. 기존 활성 관리/학습 코드를 변경하거나 관리자를 중단하지 않았다. 이번 별도 [analyze.py — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1648)는 Job 원시로그를 방법별 한 번씩 읽어 감사하고 독립 경로에 합본을 생성한다. 완료된 학습 상태와 원래 부모의 보고 상태를 구분한다.

원시 지표는 [summary.json — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1649), 공식 평가648점은 [accuracy.csv — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1650)다. 재실행은 `analyze.py`의 출력 경로를 새 결과 묶음으로 바꾼 사본에서 수행한다. 기존 산출을 덮어쓰는 재실행은 거절한다.
