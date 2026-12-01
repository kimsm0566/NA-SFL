# NA-SFLv7 고정 λ Sweep — GPU1

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


작성일: 2026-11-07 (Asia/Seoul).

사용자 후속 지시로 Probe 계산값을 그대로 쓰지 않고 **λ∈{0,0.5,1.0,2.0}**으로 비교한다. λ=1.0은 기본값,0.5와2.0은 약/강 비교이며 β=.1·τ=.1을 유지한다. 이번 단계는 기존 명세의 짧은 수렴 확인에 해당하는 **각 fresh10round**다. 100round는 자동 실행하지 않는다.

## 실행 상태

2026-11-07 01:02:47 KST GPU1 supervisor350830/첫 child350837을 시작했다. [현재 status — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1077)와 각 native run의 `round_metrics.json`을 우선한다. 시작 기록은 네 조건 완료를 의미하지 않는다.

| 순서 | λ | 학습 |
|---|---:|---|
| 1 | 0 | 기존 v6 Prototype+RandomSD10%/W2 기준선, Local Contrastive 없음 |
| 2 | 0.5 | v7, Local gradient 실제 적용 |
| 3 | 1.0 | v7 기본값, Local gradient 실제 적용 |
| 4 | 2.0 | v7 강한 가중치, Local gradient 실제 적용 |

GPU1 Quadro RTX5000 UUID `GPU-029a0a4c-92bf-adf8-8c9f-2b082a20dd50` 한 장에서 순차 실행한다. GPU0 네 방법 실험·source166개는 유지한다. 새 컨테이너·패키지·GPU 회귀 suite·Probe 재학습은 없다.

## 공통 조건과 근거

완료된5round Probe와 같은 실제 검증 source174개를 그대로 사용한다. [준비/Probe](../02-v7-probe-gpu1/README.md)와 원시 결과는 변경하지 않는다. 원래 v6 Proto+SD10%/Fast8 Slow0·5/ResNet18 CIFAR stem/cut2/10×3000/Dirichletα.1/B128,last56/Adam.001,wd.0005/seed42/DualBN/W2/FCFS/Server Job당1Step을 유지한다.

서버 Loss는 `.8 SD CE + .2 ProtoCE + .02 MSE`이고 β=.1이다. Client만 `λ Local Contrastive`를 추가한다. R1은 공통 Anchor 구축으로 Local을 적용하지 않고 R2~10부터 v7의 전체배치 Local gradient를 기존 그룹 평균 server gradient와 결합한다. Client는2개 배치당 한 Step이다. λ0는 원래v6 method이므로 Anchor DL/Local gradient 연산이 없다.

Client F.3/B.6초, Mininet Fast100/100·Slow20/50Mbps·RTT10·라운드별 독립±10%/rate_seed42다. GPU0에서 별도로 수행 중인 FLOPs/SD100% 비교와 다른 실험이다. 네 조건 모두 Probe checkpoint를 이어 쓰지 않고 같은 초기값·데이터·분할·전용 RNG에서 시작한다. Live FCFS 순서와 정확도 궤적의 bitwise 동일성을 요구하지 않는다.

Probe는 가중치의 대략적인 규모를 확인하는 근거다.0.8836155와0/.4418078/.8836155/1.767231은 당시 측정 이력으로 보존하지만 이번 Hyperparameter가 아니다. 과거 Probe에서 환산한 norm 비율은 실제 λ Sweep 중 변할 수 있으므로 실제 ratio/cosine도 따로 기록한다.

논문 설명 예시:

> We evaluate the contrastive loss weight λ over {0, 0.5, 1.0, 2.0}, with λ = 0 corresponding to the baseline without contrastive learning. We use λ = 1.0 as the default and keep β = 0.1 and τ = 0.1 fixed.

## 실행·검증·자동 정리

[설정 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1078), [네 input YAML — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1079), [고정 후보 결정 근거 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1080), [관리 코드 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1081), [소스 동결 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1082).

관리자는각 조건 종료 후 10round/30만 visits/Client1200·Server2400Steps/완전 drain·network closed·파일/source hash·최종 모델·공통 초기값/데이터/실제 링크 속도표를 확인한 뒤 다음 조건을 시작한다. v7에는 R1 skip120그룹/R2~10 실제 Local 적용1080그룹을 요구한다. 학습 또는 감사 실패 시 다음 조건을 실행하지 않는다. 마지막5평균·최종/최고 정확도·시간·메모리·실제 gradient ratio/cosine·Local 연산시간을 비교 CSV/JSON과 정확도 PNG/PDF로 자동 저장한다.

기본값1.0은 유지한다. 짧은 실험의 마지막5평균 우선·wall tie-break로 표시하는 탐색상 최고 조건은 참고 보고이며 사용자 지정 기본값을 자동 변경하지 않는다. 다음100round를 생성하거나 시작하지 않는다. 최종 모델은 기존 실험별1개/전역최신5개 정책을 따른다. 원시 결과/source snapshot/manifest는 보존한다.

모델 없는 관리 순서·실패 시 후속 차단 검사3개를 RED→GREEN으로 확인했다. Source174개와 canonical166개 hash, 고정 config4개/β·τ/공통 base contract, GPU1 CUDA allocation/busy/free guard를 확인하고 실행했다. 학습 자체는 native CUDA 필수 경로다.

```bash
docker exec -w /workspace/HSFL/src/results/20261107_na_sfl_v7_probe_gpu1/launch_source \
  -e CUDA_VISIBLE_DEVICES=GPU-029a0a4c-92bf-adf8-8c9f-2b082a20dd50 \
  -e OMP_NUM_THREADS=2 -e NA_SFL_CONTAINER_NAME=hsfl-keepalive hsfl-keepalive \
  python -u run_exp_main.py \
  --config /workspace/HSFL/src/results/20261107_v7_lambda_sweep_gpu1/inputs/lambda_0.yaml
```

위는 supervisor가 이미 실행한 첫 조건의 명령 예시다. 중복 실행하지 않는다. 이후 동일 명령의 config만 lambda_0p5/1/2로 바꿔 순차 실행한다. 현재 진행 조회는 다음과 같다.

```bash
docker exec -w /workspace/HSFL/src -e CUDA_VISIBLE_DEVICES= hsfl-keepalive \
  python -c 'from pathlib import Path; print(Path("results/20261107_v7_lambda_sweep_gpu1/status.json").read_text())'
```
