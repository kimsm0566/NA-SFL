# v7 Feature Representation 진단

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


작성일: 2026-11-07 (Asia/Seoul).

## 완료 결과

16:14~16:17 KST GPU1에서 세 checkpoint 측정을156.879초에 완료했다. 기존 Round20 추론 정확도 세 개를 정확히 재현했고, 원래 checkpoint SHA·175실행소스·GPU0canonical166·Client/Server 파라미터와 BN buffer가 불변이었다. Backbone 업데이트와 모델 저장은0이며 worker 종료와 GPU1 CUDA 프로세스 없음을 확인했다. Peak allocated10.175GiB다. [완료 검증 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1114).

| 조건·Round20 | 기존 Client+Server Test | Full SD Linear Probe | GAP Linear Probe | Unit GAP Linear Probe |
|---|---:|---:|---:|---:|
| 원래 v6 | 48.81% | 65.83% | 58.60% | 59.28% |
| v7 λ=.1·R11부터 | 49.57% | 66.28% | 58.96% | 59.71% |
| v7 λ=.5·R11부터 | 40.90% | 66.36% | 59.25% | 59.34% |

기존 정확도는 CNN Server의 나머지 전체 network로 평가한 값이고, Probe는 같은 frozen Client의 특징을 받아 새로 학습한 선형 분류기의 값이다. 서로 다른 classifier·학습 자료 범위·최적화 과정이므로 Probe가 높다는 사실만으로 기존 Server 구현 오류나 특정 원인의 기여도를 증명하지 않는다. 특히 Probe는 Slow를 포함한 원본30,000개 특징을 모두 fit하며, 기존 Server의 online 학습은 Fast 전체SD/Slow SD10%+Proto를 사용했다. 작은 Probe 정확도 차이는 개선이나 통계적 동등성 입증으로 표현하지 않는다.

| Test 특징 공간·지표 | v6 | λ=.1 | λ=.5 | λ=.5 vs v6 |
|---|---:|---:|---:|---:|
| 원본 SD 클래스 내 trace 분산 | 14849.320 | 15701.323 | 13956.216 | −6.01% |
| 원본 SD 평균 norm | 178.678 | 181.936 | 172.176 | −3.64% |
| 원본 SD 클래스 중심 거리 | 35.023 | 38.889 | 53.680 | +53.27% |
| Unit GAP 클래스 내 trace 분산 | .056914 | .064483 | .093423 | +64.15% |
| Unit GAP 클래스 중심 거리 | .171489 | .203095 | .338766 | +97.54% |
| Unit GAP between/within | .255457 | .326487 | .681763 | +166.88% |

λ=.5에서 원본 SD 클래스 내 분산은 소폭 줄었지만 norm도 줄었다. 실제 Contrastive 입력인 Unit GAP에서는 클래스 내 분산이 오히려 커지고 클래스 간 거리와 상대 분리 지표가 더 커졌다. 따라서 이 세 **Warmup20R** checkpoint에서 “각 클래스 특징이 과도하게 뭉쳐 분류 정보를 크게 잃었다”는 가설은 지지되지 않는다. 방향 공간의 절대 클래스 내 분산이 감소했다는 주장도 해당하지 않는다. Full SD/GAP/Unit GAP의 offline 선형 분류 성능이 함께 떨어지는 현상은 관찰되지 않았다.

현재 결과는 Client 특징에 선형적으로 읽어낼 수 있는 상당한 분류 정보가 남아 있지만 기존 Server와 결합한 성능은 낮을 수 있음을 보여준다. 다음 원인 후보는 학습 중 Client 특징 변화에 대한 Server의 적응, FedAvg 이후 두 부분의 결합 적합도, online SD/Proto 목적 및 데이터 범위 차이다. 기존 DualBN을 적용한 조건이며, 이번 측정만으로 BN이나 Server 최적화를 원인으로 확정하지 않는다. 현재 중심 간 거리는 평가 표본으로 새로 계산한 class mean이고, 저장된 이전-round Global Anchor와의 직접 정렬 오차는 아니다.

Probe27개 중14개가200iteration 한도에 도달했고 최종 objective gradient∞ residual 최대7.87e-4였다. 유한 동일 예산의 선형 Probe 결과로 보고하며 최적 선형 분리성·정보 손실0·다른 seed/round의 일반성을 입증하지 않는다. 직전 Early R2/5/10 Gradient 진단에서의 강한λ 성능 저하 원인을 이 Warmup20R 한 번으로 확정하지 않는다.

[Round20 특징 공간과 Linear Probe 비교 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1115)

[PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1116) · [주 비교표 CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1117) · [전체 geometry CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1118) · [선택 Probe CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1119) · [후보별 수렴 CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1120) · [원시 측정 JSON — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1121).

## 비교 범위

GPU1에서 기존 Round20 최종 checkpoint 세 개를 읽어 원래 v6와 v7 λ=.1/.5의 Client 특징을 비교한다. **두 v7은 Contrastive를 Round11부터 적용한 Warmup 조건**이다. 직전 Round2·5·10 온라인 Gradient 진단의 모델은 보관 정책에 따라 폐기됐으므로 그 초기 학습의 연속 측정으로 표현하지 않는다. 원래 v6는 Prototype+Random SD10%/W2/DualBN 기준선이며, 현재 GPU0 네 방법 비교의 Prototype 제거·전원 SD100% 조건과 구분한다.

추가 backbone 학습, λ 탐색, 100round 실험, GPU0 작업은 없다. Client/Server는 `eval()`·전체 파라미터 고정 상태이고, Linear Probe의 선형 분류기만 CUDA에서 학습한다. 입력 checkpoint와 원래 결과·소스는 보존하며 새로운 모델 파일을 저장하지 않는다.

결과 경로는 [20261107_v7_feature_representation — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1122)다. [status — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1123)를 우선하고, 실행 시작을 전체 완료로 표현하지 않는다.

## 동일 데이터와 측정 정의

- Fit: 기존 열 Client의 공통 학습 이미지 30,000장. 평가 transform만 사용한다.
- Validation: 그 모델이 학습하지 않은 나머지 CIFAR10 학습 이미지 20,000장 중 seed42로 클래스당300장, 총3,000장. 기존30,000장과 겹치지 않는다.
- Test: 공식 Test10,000장. Probe regularization 선택에 사용하지 않는다.
- 모든 checkpoint에서 같은 sample ID·순서·transform을 사용하고, 원래 데이터/분할 SHA를 재현한다.
- 원래 Server의 full SD 추론 정확도가 저장된 Round20 정확도와 정확히 일치해야 한다. Prototype 추론이나 Proto BN을 사용하지 않는다.

세 특징 공간을 측정한다. 원본 cut SD를 펼친32,768차원, 채널별 공간평균 GAP128차원, 실제 Contrastive 입력과 같은 unit-normalized GAP128차원이다. 세 view의 cache는 독립적이다.

클래스별 평균을 μc라고 할 때 intra-class variance는 클래스 내 `E[||z−μc||²]`의 표본수 가중 평균(trace, population denominator)이다. 클래스 동등 가중 macro와 차원당 분산도 남긴다. Inter-class distance는45개 클래스 중심 쌍의 평균 Euclidean 거리다. 표본수 가중 between trace와 within trace의 비율(Fisher), 특징 norm도 기록하고 `within + between = total`을 수치 검증한다. 원본 특징 진폭 변화와 방향 구조 변화를 구분하기 위해 unit GAP 결과를 함께 해석한다. 원본 geometry는 Probe 표준화 전에 측정한다.

Probe는 fit30k만으로 각 차원의 평균/표준편차를 구하고 validation/test에 같은 변환을 적용한다. std floor는1e-5다. Full-batch softmax CE + `.5×L2×||W||²`의 선형 분류기이며 bias는 정규화하지 않는다. 모든 조건에서 zero initialization·CUDA FP32/TF32 off·LBFGS max_iter200/max_eval250/history20/strong_wolfe를 동일 적용한다. L2 후보는1e-4/1e-3/1e-2다. Validation accuracy→낮은CE→큰L2 순으로 선택하고 선택한 head만 Test를 한 번 평가한다. 학습 gradient residual·반복 횟수·budget 도달을 기록하며, 유한 최적화 예산을 최적 선형 분리 가능성의 수학적 증명으로 해석하지 않는다.

Geometry의 집계는 GPU float64, 추론과 Probe는 GPU FP32다. 실험 단위는 checkpoint3개/view3개/head 후보27개이며 backbone update와 모델 저장은0이다.

## 검증과 실행

사전 AST·동일 held-out split·클래스별300장·fit과 disjoint 검사를 통과했다. 독립 read-only 검토에서 launch 차단 문제는 없었으며 solver 수렴 한계와 Warmup20R 범위를 보고하도록 권고했다. 실제 실행 중 원래 정확도 재현·유한 특징·분산 분해·unit feature energy·Client/Server 파라미터 및 BN buffer 불변·`.grad is None`·입력 checkpoint SHA·기존175/canonical166 source 불변을 확인한다.

```bash
docker exec -d -w /workspace/HSFL/src/results/20261107_v7_feature_representation \
  -e CUDA_VISIBLE_DEVICES=GPU-029a0a4c-92bf-adf8-8c9f-2b082a20dd50 \
  -e OMP_NUM_THREADS=2 hsfl-keepalive \
  bash -c 'python -u analyze.py > analysis.log 2>&1'

docker exec -w /workspace/HSFL/src/results/20261107_v7_feature_representation \
  -e CUDA_VISIBLE_DEVICES= hsfl-keepalive python render.py
```

기존 status가 있으면 분석 실행기는 덮어쓰기를 거절한다. 위 명령은 최초 실행 명령 기록이며 완료 결과를 임의로 재학습하는 지시가 아니다. Figure는 기존 JSON을 CPU에서 집계해 생성하며 모델 연산은 없다.

[실행기 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1124) · [사전 protocol — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1125) · [입력 checkpoint SHA — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1126) · [환경 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1127).
