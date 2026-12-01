# NA-SFLv3 → v4 / GPU1 / 각 100round

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


2026-11-03 15:04:56 KST 사용자의 요청으로 기존 `hsfl-keepalive` 컨테이너에서 순차 실행했고, **같은 날21:36:11에 두 조건 모두100round 정상 완료**했다. GPU1 **Quadro RTX 5000**만 사용했다. 전체 관리 프로세스 wall은6시간31분14초다. [최종 실행 상태 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0851).

## 최종 결과 — 2026-11-04 확인

| 방법 | 완료 Round | 최종 Test | 최고 Test | 마지막10round 평균 | 학습 누적 wall |
|---|---:|---:|---:|---:|---:|
| NA-SFLv3 | 100 | 57.46% | 62.83% (99round) | 57.54% | 3시간15분45초 |
| NA-SFLv4 | 100 | 57.67% | 58.82% (83round) | 54.29% | 3시간14분23초 |

학습 누적 wall은 초기 모델 배포부터 마지막 평가까지다. 별도 Python/GPU/Mininet 준비와 최종 저장·그래프 처리를 포함한 실행 wall은 v3 11766.414초, v4 11687.705초다. v3 최종 모델 저장 완료18:21:02, v4 21:35:59이며 후처리/보관 감사까지21:36:11에 끝났다.

두 조건 모두300만 sample visits·Server/Client 각각24,000updates를 완료했다. 총600만 visits·각48,000updates다. 초기 Client/Server hash, 데이터·분할 hash, 전체 네트워크 속도표 hash가 일치한다. Fast SD19,200건·Slow Prototype4,800건/조건이며 Aux0개다. v4는 Pseudo-SD97,984개를 생성했고, 첫 round의 bank 부족248class event 이후 donor를 사용했다. 마지막 bank는 전 class64개다. 목표65/70/72/74%는 두 조건 모두 미도달했다.

v4 최종 정확도는 v3보다0.21pp 높지만 최고 정확도는4.01pp, 마지막10round 평균은3.25pp 낮다. 이번 단일 seed에서는 Residual 기반 Pseudo-SD를 추가한 뚜렷한 정확도 개선을 확인하지 못했다. 시간 차이는81.688초(약0.70%)로 작으며 반복 실험으로 검증한 우위는 아니다.

[정확도 비교 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0852)

얇은 선은 각 round 원시 정확도, 굵은 선은 최근10round 이동평균이다. [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0853) · [결과 CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0854) · [분석 요약 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0855).

2026-11-04 완료 확인에서 두 실행의 artifact35/36개와 동결 소스46개씩을 manifest SHA-256으로 대조했다. 모든 round의3만장·240updates, 두 방법의 동일 초기값·분할·네트워크를 확인했다. 두 Mininet 실행은 closed=true·cleanup error0이며 학습 프로세스와 실험 전용 namespace가 남지 않았다. 실제 최종 모델5개도 크기/hash를 대조했고 [보관 문서](../../10-24/01-storage-policy/README.md)가 갱신돼 있다. [완료 감사 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0856). 이 확인은 저장된 결과의 CPU 분석이며 새 GPU 학습이나 회귀 suite를 실행하지 않았다.

## 실행 조건

| 항목 | 값 |
|---|---|
| 순서 | NA-SFLv3 100round → 정상 완료 후 NA-SFLv4 100round |
| GPU | 물리 GPU1, `GPU-029a0a4c-92bf-adf8-8c9f-2b082a20dd50` |
| CUDA 선택 | 위 UUID를 `CUDA_VISIBLE_DEVICES`로 지정, 프로세스 내부 `device=0` |
| 모델 / 데이터 | CIFAR-stem ResNet18 / CIFAR10 / cut2 |
| Client / 분할 | 10명 × 3,000장, Dirichlet α=0.1, seed42 |
| 학습 | B128·마지막56, local epoch1, Adam0.001, wd0.0005, FP32·TF32 off |
| Client 연산 목표 | Forward0.3초, Backward+Adam0.6초; partial batch는 표본 수 비례 |
| 서버 | Shared Server1개, individual FCFS, Job마다 update1회 |
| Slow Client | 0번·5번: SD 대신 class Prototype/counts 전송 |
| Fast Client | 나머지8명: SD+labels 전송 |
| 링크 | 독립 Mininet TCP, Fast UL/DL100/100Mbps, Slow20/50Mbps, RTT10ms |
| 전송률 변동 | Client/방향별 독립 ±10%, 한 round 안에서는 고정, rate_seed42 |
| Prototype | Fast SD/Proto 가중치 각각0.5, Slow Proto1.0, β0.1, MSE |
| v4 Residual | 이전 완료 round, class별64개, pseudo4개/class, 최소 donor2개, γ0.25, recenter 및 Client pseudo gradient 적용 |

두 조건은 같은 초기값·분할·100round 속도표를 사용한다. 속도표 SHA-256은 `7c036779efc07c6b7fe1dad1de1437da1d4130a1994d20558cff2267b8dee414`다. 각 조건 300만 sample visits, Server/Client 각각24,000updates를 목표로 한다. Aux/Concat 없이 전원 서버의 입력 gradient로 Client를 갱신한다. v4 첫 round는 이전 Residual bank가 없어 Proto-only이며 다음 round부터 Pseudo-SD를 사용한다.

Client 연산 목표는 공유 GPU에서 적용하는 가정 시간이다. 기록하는 시간은 실제 TCP·학습·FedAvg·평가를 포함한 wall이며 독립된10개 물리 Client의 실측은 아니다. live FCFS 순서는 같은 seed에서도 달라질 수 있다.

## 보관 위치와 시작 검증

- [전체 계획과 명령 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0857)
- [실행 상태·현재 조건·완료 라운드 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0858): 실행 중 약30초마다 갱신한다.
- [v3 설정 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0859) · [v4 설정 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0860)
- [동일 네트워크 시나리오 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0861)
- [시작 전 GPU — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0862) · [기존 모델5개 대장 사본 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0863)
- [동결 소스 hash — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0864)와 같은 폴더의 `source_snapshot/`.
- [v3 console — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0865), 이후 생성되는 `v4.console.log`. 각 조건 폴더 아래 고유 run ID에 원시 지표·네트워크 기록·그래프·최종 모델을 저장한다.

시작 전 GPU1 compute process0개, 약15.7GiB 여유를 확인했다. 실행 소스/설정46개 모두 CPU193개를 통과한 공개 배포 manifest와 SHA-256이 같았다. 기존 최종 모델5개도 실제 크기와 SHA-256을 대조했다. 새 GPU 회귀 suite나 별도 GPU 검증 학습은 실행하지 않았다. 시작 후 실제 학습 프로세스가 GPU1 UUID에만 나타나는 것을 확인했다.

기존 단일 실행기 `run_exp_main.py`를 조건별 새 subprocess로 실행한다. 대화가 끝나도 기존 컨테이너의 관리 프로세스가 v3 종료를 기다리고, 정상100round·표본수·update수·GPU·소스·네트워크 일치 여부를 확인한 후 v4를 시작한다. 오류가 나면 대기열을 중단하고 `status.json`과 `supervisor.exception.log`에 남긴다. 자동 재시도는 없다. 이전에 취소한 GPU0 v3/v4/v2/v1 대기열은 재개하지 않았다.

조건 완료 후 각 실험 최종 checkpoint1개·전체 최신5개 정책을 적용하고 [보관 문서](../../10-24/01-storage-policy/README.md)를 갱신한다. 기존 지표·로그·source snapshot은 보존한다. 두 조건 모두 완료되면 결과 묶음에 `summary.json`, `comparison.csv`를 생성한다. 학습 중 활성 Python/YAML을 변경하지 않는다.

## 재현 명령

아래는 **동일 조건을 새로 시작하는 명령**이다. 이번 실행은 완료됐으므로 재실행할 때는 새 결과 경로를 지정한다. `v3` 완료 후 마지막 경로를 `v4.yaml`로 바꿔 실행한다.

```bash
docker exec -w /workspace/HSFL/src \
  -e CUDA_VISIBLE_DEVICES=GPU-029a0a4c-92bf-adf8-8c9f-2b082a20dd50 \
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID -e NA_SFL_CONTAINER_NAME=hsfl-keepalive \
  -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 \
  -e MPLBACKEND=Agg hsfl-keepalive \
  python -u run_exp_main.py \
  --config results/20261103_na_sfl_v3_v4_gpu1/inputs/v3.yaml --device 0
```

현재 설정은 `rounds: 100`, `smoke_test: false`, 전체3만장/round다. 목표 정확도70% 도달 여부는 TTA 지표로 기록하며100round 전에 조기 종료하지 않는다.

## 첫 라운드 실제 완료 확인

시작 직후 v3 round1에서3만장·Fast SD192건·Slow Prototype48건·Client/Server 각각240updates·Aux0개를 확인했다. Global Prototype은 전체3만장을 집계했다. Test14.11%, 누적 wall120.398초(초기 배포 포함), 해당 round wall111.906초, peak allocated5.39GiB·reserved6.74GiB였다. 이 문단은 당시 시작 확인 이력이며 최종 결과는 위 표를 따른다. [시작 감사 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0866).
