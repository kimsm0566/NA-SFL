# NA-SFLv1~v5 라운드별 idle·시간 비교

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


최초 작성일: 2026-11-05 (Asia/Seoul). 완료된 각100round, 총500round/120,000Jobs를 CPU로 사후 집계했다. 기존 통합 비교와 같은 버전 매핑을 사용하며, 새 GPU 학습·모델 재평가는 수행하지 않았다.

## 공통 학습 구간 기준

학습 구간만 분모로 사용하고 초기 모델 배포·FedAvg·평가·라운드 사이 보고서 작성은 제외한다. 표는100round 평균 시간이며, 비율은100round의 시간을 합한 후 계산했다. Client 수치는 해당 그룹의 Client당 평균이다.

| 방법 | 학습/round | Fast8명 idle (시간/round) | Slow0·5 idle (시간/round) | Server idle (시간/round) |
|---|---:|---:|---:|---:|
| NA-SFLv1 | 165.412초 | 85.804% (141.930초) | 85.818% (141.953초) | 81.055% (134.075초) |
| NA-SFLv2 | 165.411초 | 85.795% (141.914초) | 85.802% (141.925초) | 80.561% (133.257초) |
| NA-SFLv3 | 103.294초 | 79.503% (82.122초) | 79.439% (82.056초) | 73.368% (75.785초) |
| NA-SFLv4 | 102.437초 | 79.342% (81.275초) | 79.275% (81.207초) | 71.634% (73.379초) |
| NA-SFLv5 | 102.302초 | 79.307% (81.133초) | 79.273% (81.098초) | 72.226% (73.889초) |

Client busy는 Forward→activation 준비, activation 준비→SD host staging 시작의 준비, Auxiliary 연산(있는 경우), Backward→compute 완료 구간의 **합집합**이다. F0.3/B0.6초, v1/v2 Aux 목표 등 명시한 pacing을 포함한다. Slow Aux와 backward는 같은 구간이므로 중복 계산하지 않는다. 통신·gradient/송신 credit 대기, 데이터·관리 및 라운드 종료 대기는 idle이다.

Server busy는 **batch당 한 번**의 Forward/Backward/Adam CUDA Event 시간 합이다. v2 Concat의 동일 batch 시간을 각 Job에 중복 합산하지 않는다. Server 전체 서비스 구간(검증/준비/CPU overhead 포함)을 busy로 세는 보조 정의도 CSV/JSON의 `server_service_idle_pct`로 보존했다. 이 값은 물리 공유 GPU utilization이나 큐가 비어 있던 시간의 비율이 아니다.

v1→v5 학습 구간은165.412→102.302초로38.153% 짧아졌다. Fast Client의 idle도141.930→81.133초로 줄었다. v3~v5는 학습 시간과 Client idle이 비슷하고, Server 모델 기준 idle은 v4가 가장 낮다. 이는 각 실행의 관측값이며, 정확도나 TTA의 우열을 뜻하지 않는다.

## 실제 라운드별 곡선

[라운드별 학습 시간 및 Client/Server idle — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0962)

원시100round를 그대로 표시했다. 점선v1/v2는 거의 겹친다. 평활·보간·하드웨어 환산은 없다. [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0963) · [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0964) · [500개 라운드 CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0965).

[평균 busy와 idle 시간 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0966)

[평균 시간 PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0967).

| 방법 | 학습 시간 최소~최대/round | 초기 배포·평가·기록 등을 포함한 기존 누적시간÷100 |
|---|---:|---:|
| NA-SFLv1 | 165.201~165.647초 | 177.483초 |
| NA-SFLv2 | 165.226~165.637초 | 177.421초 |
| NA-SFLv3 | 99.494~106.977초 | 117.451초 |
| NA-SFLv4 | 98.328~105.995초 | 116.634초 |
| NA-SFLv5 | 97.975~106.036초 | 116.222초 |

마지막 열은 기존 `elapsed_wall_s` 최종값을100으로 나눈 값이다. 초기 배포와 보고서 시간도 포함하므로 학습 구간 및 FedAvg 포함 idle의 분모와 다르다.

## 모델 전송을 포함한 공통 보조 기준

모든 버전에 남아 있는 `network_metadata.json → model_traffic.wall_s`의100회 업로드/다운로드를 학습 구간에 더했다. 초기1회 배포는 제외한다.10명은 병렬이므로 Client별 시간을 합산하지 않고 각 단계의 wall을 사용했다.

| 방법 | 모델 UL/round | 모델 DL/round | 학습+기록된 모델 전송/round | Fast idle | Slow idle | Server idle |
|---|---:|---:|---:|---:|---:|---:|
| NA-SFLv1 | 1.439초 | 0.616초 | 167.467초 | 85.978% | 85.992% | 81.288% |
| NA-SFLv2 | 1.440초 | 0.614초 | 167.465초 | 85.969% | 85.976% | 80.800% |
| NA-SFLv3 | 1.231초 | 0.532초 | 105.056초 | 79.847% | 79.784% | 73.815% |
| NA-SFLv4 | 1.227초 | 0.529초 | 104.193초 | 79.690% | 79.624% | 72.112% |
| NA-SFLv5 | 1.228초 | 0.528초 | 104.058초 | 79.656% | 79.623% | 72.695% |

이 표의 모델 전송 wall은 전송 함수 내부 단계의 기록이다. 함수 호출 전 packet 준비, FedAvg CPU 평균, optimizer reset 등은 포함하지 않아 **FedAvg 전체 시간으로 표기하지 않는다**. v1/v2의 Client+Aux state payload는3,306,880bytes/Client, v3~v5는 Client state만2,709,328bytes/Client다. 공유 Server 모델은 FedAvg 전송하지 않는다.

## FedAvg 전체가 기록된 v3~v5

`aggregation_wall_s`에는 바깥 업로드·CPU 평균·다운로드·reset이 포함된다. 모델 UL/DL을 다시 더하지 않는다. 기존과 같은 busy 정의를 유지하고, 추가 FedAvg 구간은 비학습 idle로 센다. 평가·초기 배포는 제외한다.

| 방법 | FedAvg 전체/round | 학습+FedAvg/round | Fast idle | Slow idle | Server idle |
|---|---:|---:|---:|---:|---:|
| NA-SFLv3 | 2.176초 | 105.469초 | 79.926% | 79.864% | 73.918% |
| NA-SFLv4 | 2.177초 | 104.613초 | 79.772% | 79.706% | 72.224% |
| NA-SFLv5 | 2.182초 | 104.485초 | 79.739% | 79.706% | 72.806% |

v1/v2는 당시 전체 aggregation wall 및 CPU 평균/reset duration을 기록하지 않았다. 미기록값은 CSV에서 빈칸/JSON에서null로 남겼으며, 다른 버전 값을 대입하거나 평가 포함 시간에서 추정하지 않았다. v5의104.485초, Fast79.739/Slow79.706/Server72.806%는 앞선 FedAvg 포함 집계를 재현한다. 위 공통 전송 표의104.058초는 더 좁은 함수 내부 전송 시간 기준이므로 두 값을 혼동하지 않는다.

## 버전·조건과 해석

- v1: Mininet individual, Slow0·5 Aux gradient, 전원Aux 학습·FedAvg. v2: 같은 구성+Server Concat. 과거 네트워크 없는k0~10 sweep과 구분한다.
- v3: 최초0.5SD/0.5Proto·공통BN. v4: 이 구성+이전round Fast residual Pseudo. v5: Prototype+Random SD10%·0.8SD/0.2Proto·DualBN. 별도의v3 DualBN ablation 및 진행 중SD-only 조건은 이5조건에 넣지 않았다.
- 모두 같은 Quadro RTX5000 UUID, CIFAR10 ResNet18/cut2, Client10×3000, seed42·초기Client/Server·데이터/분할이다.
- v1/v2 링크는 고정, v3/v4/v5는round별±10%다. Aux 유무·Loss/BN 등도 바뀌므로 시간 차이를 단일 알고리즘 요소의 인과효과로 해석하지 않는다. 단일seed/live FCFS 도착 순서 차이가 포함된다.

과거v1/v2 `idle_breakdown_20261101.json`의Server80.370/79.904%는 서비스 구간 전체를 busy로 센 값이다. 이번 주표는 전 버전 CUDA F/B/Adam으로 통일해81.055/80.561%이며, 보조 서비스 정의로 기존값도 재현했다. Client 주표에는v5와 맞춰 activation 준비→staging 전 준비도 busy에 포함했다.

## 검증·산출물

- 총500round/120,000Jobs/5,000Client-round의 완전성, Client single-in-flight·시간 순서, Server 서비스 구간 비중첩, busy+idle 합을 확인했다.
- 각100×2단계×10Client의 실제 모델 전송 tag·payload/wire 합을 검증했다.
- 원래manifest에 기록된 입력·동결소스hash를 대조했다. 분석 입력70개가 작업 전후 같고 활성Python/YAML111개도 불변이다.
- v3/v4/v5 기존100round Server 보고서, v1/v2 이전Client compute 및Server service 정의, 기존v5 학습/FedAvg 분석을 재현했다. CSV에서 독립적으로 가중 비율·합계를 다시 계산했다.
- 일회성분석 .py/.sh 파일·새checkpoint를 만들지 않았다. 기존컨테이너의matplotlib3.9.4로CPU그림만 생성했다.

[요약 CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0968) · [그룹별 CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0969) · [5,000Client-round CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0970) · [정의·버전·요약 JSON — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0971) · [독립 재검증 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0972) · [입출력·활성소스hash — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0973).

[기존 정확도·시간 비교](../01-na-sfl-v1-v5-comparison/README.md) · [기존v5 idle 상세](../04-v5-idle/README.md).
