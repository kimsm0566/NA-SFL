# v7 MSE와 Local Contrastive Gradient 분리 진단

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


작성일: 2026-11-07 (Asia/Seoul).

## 완료 결과 — 14:55 KST

GPU1에서308.732초 동안3개 모델×120group=360group·총90,000방문을 측정했다. 학습 업데이트/추가평가/모델 저장은0이며 worker가 종료되고 GPU1 메모리가6MiB로 돌아온 것을 확인했다.240개 입력 batch의 hash가 세 모델에서 같고175개 실행소스·GPU0canonical166개·입력checkpoint3개 bytes가 불변이다. Loss별 gradient 합과 전체 Loss의 gradient 상대 오차는3.02~4.02×10^-7였다.

| 고정20R 모델 | MSE–Con 평균 cosine | MSE–Con 음수 group | MSE/분류CE norm 중앙값 | Con/분류CE norm 중앙값 |
|---|---:|---:|---:|---:|
| v6 기준선 + 가상Con.1 | +.0516 | 26.67% | .0785% | .2492% |
| λ.1 Warmup | +.1541 | 6.67% | .0774% | .4059% |
| λ.5 Warmup | +.4355 | 0.00% | .0925% | 6.2314% |

분류CE는 `.8 SD CE+.2 Proto CE`이고, MSE와 Con은 실제계수 `.02`와λ를 반영한 Client parameter gradient다. 양의 cosine은 비슷한 방향, 음수는 순간적으로 상충하는 방향이다. 세 모델 모두 MSE와 분류CE의 평균cosine은+.63~+.66이며 음수group은0이다. Con과 분류CE의 음수group은 각각1.67/2.50/0.00%였다.

λ.1의 MSE–Con 음수8group은Fast에만 있고 Fast8.33%/Slow0%였다. Con–분류CE 음수3group은Slow에만 있고 Fast0%/Slow12.5%였다. 해당 group 수는작으며 학습 전체의 충돌률로 일반화하지 않는다. λ.5에서Con과Proto CE 단독 음수group은13.33%이지만 분류CE 합과는0%여서 구성 loss와 합의 방향을 구분한다.

MSE가Con 방향의10% 이상을 상쇄한 group은 세 모델 모두0개였다(가중MSE의Con방향 투영 `dot(g_MSE,g_Con)/||g_Con||² < -.1` 기준). 이 지점에서는 MSE–Con의 강한 상쇄가 성능 저하의 주원인이라는 근거가 없다. 특히 성능이 더 낮은λ.5 모델이 오히려 두항의 방향이 더 잘 맞았다. 같은방향이어도 목표Anchor의 품질/표현 정렬과 분류 일반화의 차이가 남을 수 있으나 본측정으로 그원인을 확정하지 않는다. 초기 학습중 충돌 여부는 해당시점의 분리계측이 추가로 필요하다.

[상세지표CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1095) · [그룹원시CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1096) · [검증 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1097).

[Gradient 분리 진단 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1098)

사용자는 MSE와 Local Contrastive의 gradient 충돌 여부를 물었다. 기존 학습 로그는 Con과 **SD CE+Proto CE+MSE 전체 Server gradient**만 비교하므로 MSE와 Con만의 충돌 여부를 복원할 수 없다. λ.1 Warmup의 기존 online Con/Server cosine 음수 비율17.333%는 MSE 단독 충돌률이 아니다.

## 측정 범위

기존 GPU1에 남은20round 기준선·λ.1 Warmup·λ.5 Warmup final checkpoint3개를 읽기 전용으로 사용한다. 각 모델을 다음 Round21 시작의 고정 파라미터 상태로 놓고,20round Global Prototype을 MSE target/Con Anchor로 동일하게 사용한다. 전체10×3000개 분할·기존 shuffle/augmentation seed21·B128/last56·Slow0/5 RandomSD10%·DualBN train mode를 유지한다. 모든 조건의 실제 입력 batch bytes를 hash로 대조한다.

같은 Client 파라미터에서 `.8 SD CE`, `.2 count-weighted Proto CE`, `.02 MSE`, `λ Con`의 gradient를 각각 구하고 두 mini-batch의 평균을 비교한다. 각 group마다 Client/SD/Proto BN buffer를 원래 값으로 복구한다. 기준선에서 λ.1 Con을 측정하는 것은 가상으로 추가했을 때의 gradient이며 기존 기준선 학습에는 Con이 없었다.

## 지표와 확인

- MSE–Con, MSE–분류 CE, Con–분류 CE 및 두 CE 분기의 cosine 평균·음수 비율.
- 실제 가중 gradient norm을 분류 CE norm으로 나눈 값. 방향이 충돌해도 norm이 작으면 영향이 작을 수 있다.
- 분류 gradient 방향에 대한 각 보조 gradient의 signed projection.
- 실제 GPU1 FP32/TF32 off, 모델당120group·총360group/90,000 방문, 첫 group에서 Loss별 gradient 합과 전체 gradient의 일치 확인.
- Optimizer를 만들거나 step하지 않는다. checkpoint/기존 소스175/canonical166 불변과 GPU0 실험 유지를 확인한다. 새 학습/평가/Mininet/모델 저장/패키지/GPU 회귀 suite는 없다.

음수 cosine은 해당 파라미터 상태에서의 순간적인 목적 간 방향 충돌을 뜻한다. 고정20round 모델 진단은 온라인 FCFS/Adam/초기 학습 궤적을 재생하지 않으며, 그 자체로 성능 저하의 원인을 확정하지 않는다.

## 실행

[진단 코드 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1099) · [프로토콜 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1100) · [상태 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1101).

```bash
docker exec -d -w /workspace/HSFL/src/results/20261107_v7_gradient_conflict \
  -e CUDA_VISIBLE_DEVICES=GPU-029a0a4c-92bf-adf8-8c9f-2b082a20dd50 \
  -e OMP_NUM_THREADS=2 hsfl-keepalive \
  bash -c 'python -u diagnose.py > diagnostic.log 2>&1'
```

기존 결과가 있으면 덮어쓰기를 거절한다. 완료 후 같은 컨테이너에서 `python render.py`로 원시 gradient 지표를 집계·시각화한다. 모델 Forward/Backward는 전부 GPU1이며 CPU는 데이터 준비와 결과 집계/plot만 수행한다.
