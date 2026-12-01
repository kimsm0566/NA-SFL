# v7 Client 고정·Server BN/Weight 적응 진단

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


작성일: 2026-11-07 (Asia/Seoul).

## 완료 결과

GPU1에서16:32~16:41 KST에 세 모델·각 A/B/C를570.158초(9분30초)에 완료했다. C는각5epoch/1175AdamStep/150k방문, 합계3525Step/450k방문이며 Client 업데이트0·새모델저장0이다. Peak allocated5.587GiB였다. 기존3checkpoint·175frozen source·GPU0canonical166·직전feature분석23artifact의SHA불변, B모든parameter/BNaffine불변·10BN각120회갱신, C BNbuffer불변·Client상태불변·worker종료/GPU1idle을 재확인했다. [완료 검증 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1128).

| Round20 조건 | A 원래 정확도 | B BN만 재계산 | B−A | C B+서버 weight 학습 | C−B |
|---|---:|---:|---:|---:|---:|
| 원래 v6 | 48.81% | 47.29% | −1.52%p | 67.90% | +20.61%p |
| v7 λ=.1·R11부터 | 49.57% | 51.86% | +2.29%p | 68.91% | +17.05%p |
| v7 λ=.5·R11부터 | 40.90% | 48.72% | +7.82%p | 67.87% | +19.15%p |

모든 C는 validation 기준으로 epoch5를 선택했다. 선택시 validation 정확도는67.10/68.30/66.933%, B에서는45.60/49.833/48.767%였다. C Test는 선택 후에만 평가했고, 평가 데이터는 BN 재계산이나 학습 입력으로 사용하지 않았다. 모두 마지막 epoch가 선택됐으므로5epoch가 수렴 상한이나 최적 적응 성능이라고 주장하지 않는다.

가장 직접적인 관찰은 λ=.5에서 **Client와 Server 모든 parameter를 고정한 채 SD BN running 통계만 바꿔 정확도가7.82%p 회복**됐다는 것이다. 같은 조건끼리 비교한 λ=.5−v6의 격차는 A에서−7.91%p였으나 B에서는+1.43%p, C에서는−.03%p다. B−A의 조건 간 차이는+9.34%p였다. 이 고정 checkpoint에서 SD 통계가 현재 표현/평가분포에 맞는지가 실제 정확도에 큰 영향을 미친다는 근거이며, 기존 차이가 모두 Client 표현 손실 때문이라는 설명과는 맞지 않는다. 특정 과거학습 원인이나 원래7.91%p의 보편적 인과기여율로 환산하지 않는다.

C는 세 조건을 모두 크게 개선했다. 하지만 λ=.5의 C−B(+19.15%p)가 v6(+20.61%p)보다 크지 않으므로 **λ=.5만의 Server weight 적응 부족이 지배적 원인이라고 단정하지 않는다.** 현재 Client 특징은 기존 CNN Server 구조에서도 추가 학습으로 활용 가능한 표현임을 보여준다. Full SD 전체·고정 Client·CE단독·fresh Adam·추가5epoch가 함께 주어진 사후 적응이며 원래 online 학습과 같지 않다. C는 B에서 출발한 고정통계 조건이고 C-without-B arm은 없어서 BN/weight 상호작용까지 완전 분리한 factorial 실험은 아니다.

이전 v3의 Shared/Freeze/DualBN 실험은 SD와Prototype 입력의 통계 정책을 비교했다. 이번 모델은 이미 DualBN이고, 이번 B는 **현재 고정 Client에서 생성한 원본SD 분포에 SD running 통계를 다시 맞추는 개입**이다. Proto/SD 통계 혼합이 재발했다고 결론내리지 않는다. 후속 개선에서 현재 Client–Server SD 통계 정합성을 우선 살펴볼 근거는 생겼지만, 전체30k 재보정은 진단용 조건이며 실제 NA-SFL 통신 예산 내 정책으로 구현·검증된 것은 아니다.

[같은 CNN Server의 A/B/C 정확도 및 validation 곡선 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1129)

[비교CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1130) · [Validation곡선CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1131) · [BN층별변화CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1132) · [동일조건 상대격차 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1133) · [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1134) · [원시결과 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1135).

사용자 후속 요청은 Client를 고정하고 기존 Server 그대로(A), 학습 Full SD로 BN 통계만 재계산(B), Server만 추가 학습(C)을 비교하는 것이다. 직전 [Feature Representation 진단](../07-v7-feature-representation/README.md)의65.83/66.36%는 전체32,768차원 SD Linear Probe다. GAP Probe와 구분하고, 이번에는 선형 head 대신 기존 CNN Server 구조를 그대로 사용한다.

## 실행 범위

원래v6와 R11부터Con을 적용한 Warmupλ.1/.5의 같은 Round20 checkpoint 세 개를 사용한다. 직전 Early10round Gradient 모델은 이미 폐기됐으므로 초기 궤적의 연속 진단이 아니다. 입력 모델·기존 결과·175 frozen source·GPU0canonical166을 보존하며, 새 실행 소스는 `src/results/20261107_v7_server_adaptation/` 안에만 둔다. GPU1 UUID만 사용하며 GPU0 본학습은 유지한다.

Client는 `eval()`·파라미터 고정 상태로 원본 SD를 생성해 GPU cache에 둔다. Fit은 원래 공통30,000장, validation은 모델이 학습하지 않은 나머지20,000장 중 이전과 같은 클래스당300장/총3,000장, Test는 공식10,000장이다. 세 checkpoint에서 동일 sample ID·평가 transform·배치 순서를 사용한다. Validation/Test는 BN 갱신과 Server optimizer 입력에 사용하지 않는다.

| 조건 | Server 가중치 | Server BN running 통계 | 목적 |
|---|---|---|---|
| A | 기존 고정 | 기존 SD 통계 고정 | 원래 정확도 재현 |
| B | 기존 고정·BN affine포함 | Fit Full SD로만 재계산 | 통계 불일치에 대한 민감도 |
| C | B에서 시작해 전체 Server만 학습·BN affine포함 | **B의 재계산 통계를 고정** | 같은 통계에서 추가 weight 적응 효과 |

B는 Dual BN의 **SD 통계만** 사용한다. Checkpoint 모델 buffer가 SD sidecar와 일치하는지 먼저 검사하고 Proto sidecar는 건드리지 않는다. 10개 BN running mean/variance/counter를 reset하고 momentum=None·BN만train·다른모듈eval 상태에서 seed42로 섞은 Fit30,000장을 B250/정확히120개 동일 크기 batch로 한 번 통과시킨다. 이는 표준 cumulative batch-stat 재계산이며, 모든 깊은 층의 최종 eval 입력분포에 대한 수학적 전수 통계 추정과 동일하다고 주장하지 않는다. 이후 모두eval·원래momentum으로 복구한다. 모든 가중치와 BN affine은 불변이어야 한다.

C는 B에서 시작하고 Server 전체 가중치만 CE1.0으로5epoch 학습한다. 전체 Server를eval에 두어 BN running 통계를 고정하되 autograd는 켜고 BN affine도 학습한다. Fresh Adam lr.001/wd.0005/default betas/eps, B128/마지막48, 전용seed42+epoch permutation을 세 조건에 동일 적용한다. Proto/Con/MSE·네트워크·pacing은 없다. Epoch0(B)와1~5에서 validation accuracy→낮은CE→이른epoch 순으로 선택하고 선택된 모델만 C Test를1회 평가한다. 최적 모델은 GPU 메모리에만 두고 결과 기록 후 폐기한다. C가BN과weight를동시에갱신한일반fine-tuning과다르다는점을명시한다.

BN의 효과는 B−A, 추가 weight 적응 효과는 C−B로 보고한다. 이 차이는 지정한 B/C 절차에서의 사후 적응 효과이며 원래 학습 중 성능 저하의 인과 기여도나 BN 문제의 부재를 완전히 증명하지 않는다. Full SD 전체를 오프라인 재학습하므로 원래 Server가 받은 Fast전체SD/SlowSD10%+Proto·FCFS·시점별 Client 특징과 데이터 범위 및 최적화 예산이 다르다. 세 방법의 회복량과 λ.5의 추가 회복량을 함께 비교한다.

## 검증·실행 명령

모델 없는 선택/동률/protocol 제어4개를 RED→GREEN으로 검증했다. GPU/CPU 회귀 suite는 실행하지 않는다. 실제 실행은 원래 정확도 재현, B 파라미터 불변/BN120counter, C BN buffer 불변/5epoch 및1175Step, Client 파라미터·BN 불변, 입력checkpoint/기존175/canonical166 hash, 누수 없는 validation 전용 epoch 선택을 확인한다. 새로운 모델 파일과 모델 대장 갱신은0이다.

```bash
docker exec -d -w /workspace/HSFL/src/results/20261107_v7_server_adaptation \
  -e CUDA_VISIBLE_DEVICES=GPU-029a0a4c-92bf-adf8-8c9f-2b082a20dd50 \
  -e OMP_NUM_THREADS=2 -e PYTHONDONTWRITEBYTECODE=1 hsfl-keepalive \
  bash -c 'python -u adapt.py > adaptation.log 2>&1'

docker exec -w /workspace/HSFL/src/results/20261107_v7_server_adaptation \
  -e CUDA_VISIBLE_DEVICES= hsfl-keepalive python render.py
```

출력 status가 있으면 실행기는 덮어쓰기를 거절한다. 실패하면 다음 조건을 실행하지 않으며 failed.json/exception.log를 보존한다. 초기 실행/일부 조건 완료를 전체 완료로 표현하지 않는다.

[Protocol — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1136) · [입력 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1137) · [status — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1138) · [구현 계획](PLAN.md).
