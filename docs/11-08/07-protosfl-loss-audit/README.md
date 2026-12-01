# ProtoSFL Loss 대조와 E 정확도 저하 분석

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


작성일: 2026-11-08 (Asia/Seoul). 사용자 첨부 논문 5쪽 전체와 완료된 E의 원시 4,800 Job을 다시 확인했다. 이 작업은 논문·코드·기존 로그 분석이며 새 학습/평가/모델 연산은 없다. 진행 중인 두 FedOptima 실험의 소스·설정·프로세스는 변경하지 않았다.

[첨부 원문 보존본 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1284) · [전체 추출 텍스트 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1285) · [집계 검증 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1286) · [R1~20 CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1287).

원문 SHA256은 `df232879fd2dd7aef6a9f436a4e46ded29668c38914f9764653a980273ded708`이며 11월4일에 검토한 첨부본과 같다. 원문 PDF 추출에는 기존 컨테이너의 pypdf를 사용했다. 패키지 설치는 없다.

## 확인된 차이

**현재 E는 Prototype CE만으로 학습하는 ablation이며 ProtoSFL 전체 재현이 아니다.** E는 A~D의 공통 BN/MSE 제거 조건을 유지했다. Global Prototype은 계산하지만 정렬 목적함수에는 사용하지 않는다. 입력을 평균내는 연산, class-count 가중 CE, mean의 역전파는 논문과 같은 원리를 사용한다.

논문 p.3 Eq.(12)~(16)을 미니배치 크기 B, 클래스별 개수 n_c로 다시 쓰면 다음과 같다.

\[
p_{k,c}=\frac1{n_{k,c}}\sum_{j:y_j=c}f_{\phi_k}(x_j),\qquad
L_{\mathrm{ProtoCE},k}=\sum_c\frac{n_{k,c}}B\,CE(g_{\vartheta_k}(p_{k,c}),c)
\]

\[
L_{\mathrm{Align},k}=\sum_c\frac{n_{k,c}}B\|p_{k,c}-P_c^G\|_2^2,\qquad
L_k=L_{\mathrm{ProtoCE},k}+\lambda L_{\mathrm{Align},k}.
\]

Global Prototype은 클래스별 샘플 수 가중평균이다. Algorithm1은 round 시작에 local client/server 파라미터를 초기화하고, 각 배치에서 Prototype gradient를 Client에 반환하며, round 말 Client와 Server 양쪽 모델 및 Global Prototype을 집계한다. Global Prototype 갱신이 round 말에 위치하므로 기존 완료 round를 이용하는 우리의 snapshot 정책을 명백한 오류로 지목할 근거는 없다. 본문 중 집계 순서의 설명은 알고리즘보다 덜 구체적이다.

논문의 정렬은 **클래스 평균과 Global Prototype의 제곱 L2 거리**다. 개별 SD를 Global Prototype에 끌어당기는 v7 Local Contrastive와 목적함수와 적용 대상이 다르다. 논문의 분류는 학습 가능한 Server classifier g를 통한 CE이며 nearest-prototype classifier를 사용한다고 명시하지 않는다.

| 항목 | ProtoSFL 원문 | E | 기존 v6 Hybrid |
|---|---|---|---|
| Loss | ProtoCE + λ·제곱L2 정렬 | ProtoCE 1.0, 정렬 0 | .8 SDCE + .2 ProtoCE + .02 MSE 정렬 |
| Prototype CE | 클래스별 샘플 수 가중 | 동일 원리 | 동일 원리 |
| Global Prototype | Loss 정렬 기준 | 집계하지만 정렬 미사용 | 이전 완료 round 기준 정렬 |
| Server | Client별 Server-side 모델 학습 후 집계 | 지속하는 Shared Server 하나, FCFS | Shared Server 하나, FCFS |
| Client update | 배치마다 local client/server 갱신 | 2배치 Gradient 평균 후 Client 1회 | 2배치 Gradient 평균 후 Client 1회 |
| 데이터/모델 | Fashion-MNIST, CNN | CIFAR10, CIFAR ResNet18/cut2 | 동일 CIFAR10/ResNet18 |
| Client/배치/round | 100명 중 10명 선택, B32, 100R | 고정10명×3000, B128, 20R | 조건별 기존 설정 |

원문의 수치 λ, 상세 CNN/cut 구조, BN 정책, optimizer-state 수명과 정확한 추론 입력 구성은 첨부 5쪽에서 확인되지 않았다. 이 공백을 추측으로 채워 완전 재현이라고 주장할 수 없다. 논문의 100R와 우리의 20R는 참여자·표본·업데이트 정의가 달라 숫자만으로 학습량을 비교하지 않는다.

### MSE와 제곱 L2의 차이

우리 기존 cut2 특징은 `[128,16,16]`, 차원 d=32768이다. 동일한 유효 클래스 집합이면 `MSE = squared_L2 / d`다. 따라서 기존 v6의 `.02*MSE`는 원문 식 표기의 `약6.10e-7*squared_L2`에 해당한다. `beta=.1`만으로 원문 λ와 같은 강도라고 말할 수 없다. 원문의 수치 λ가 없어 **32768배를 그대로 적용할 근거도 없다**.

코드는 `na_sfl_prototype.py`의 `alignment_loss`에서 mean/sum을 선택한다. E는 config beta0에 더해 `self.prototype_only` 분기에서 alignment를 zero tensor로 만든다. **E에서 beta만 양수로 바꿔도 정렬 Loss는 활성화되지 않는다.** 완전 ProtoSFL 대조 조건을 추가하려면 별도의 명시적 옵션으로 해당 경로까지 연결해야 하며 기존 E 결과를 바꾸지 않는다.

기존 R20 v6 계열의 고정 checkpoint 진단에서는 가중 MSE/분류 CE Gradient norm 중앙값이 약 .0785~.0925%였다. 그 측정 시점에서 MSE 영향이 작았다는 근거다. E 전체의 원인이나 논문 λ의 적정값을 보여주는 측정은 아니다. [기존 진단](../../11-07/05-v7-gradient-conflict/README.md).

## 원시 로그에서 확인한 성능 차이

[E 온라인 Prototype 학습과 개별 이미지 Test의 차이 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1288)

| R20 지표 | 값 |
|---|---:|
| 온라인 Prototype 학습 정확도(원본 클래스 수 가중) | 95.1733% |
| 온라인 Prototype CE(원본 샘플 수 가중) | .143887 |
| FedAvg 후 개별 이미지 Test 정확도 | 23.86% |
| 개별 이미지 Test CE | 3.922209 |

Prototype 학습 값은 각 live Job의 optimizer step 전/train BN/각 Client local 모델에서 측정되고, Test는 round 말 FedAvg 후/eval BN에서 측정된다. **이 격차 하나로 Prototype 평균화, BN, FedAvg 중 어느 하나의 인과효과를 분리할 수 없다.** 같은 고정 모델과 같은 BN 조건으로 Prototype/개별 SD를 나란히 평가한 결과는 아직 없다.

E는 600k sample visits를 21,714개 Prototype으로 전송했다. Job당 평균 4.52375개(최소2/최대7), Prototype 하나당 평균 27.63개 샘플이다. 전체 visits 대비 대표 특징 수는3.619%다. 이는 payload byte 비율과 같지 않다. 클래스별 샘플 수/labels/header/모델 전송도 별도로 존재한다. R15 Test 최고32.33% 이후 R20은23.86%지만 Prototype CE는 계속 낮아졌다. 단순히 학습시간을 늘리면 해결된다는 근거는 없다.

전체4,800 Job에서 SD Loss0, Alignment0, `L_total=L_ProtoCE`, 개별SD 업로드0을 확인했다. Prototype CE는 `sum(count*CE)/sum(count)`이고 mean 그래프를 보존해 `1/n_c`가 Autograd로 전달된다. W2 두 그래프의 .5 Gradient 평균도 원시 기록에서 확인했다. 원래5개 CUDA 수치검증 및 완료감사는 보존하며 새 GPU 수치검사를 반복하지 않았다. 단순 CE 분모/10배 scaling 오류를 우선 원인으로 지목할 근거는 발견하지 못했다.

## 원인 후보와 해석의 한계

1. **Global Prototype을 이용한 Client 간 특징 정렬이 E에는 없다.** 이는 논문과의 확정된 차이다. 특히 Non-IID에서 local class mean이 잘 분류돼도 Client별 특징 표현이 서로 맞아야 한다는 제약이 약할 수 있다. Global model FedAvg는 수행되므로 모든 Client 정렬 수단이 없다고 표현하지 않는다. 정렬 복구가 정확도를 올릴지는 미검증이다.
2. **Shared Server 학습과 Client FedAvg 후의 적합성 차이.** 논문은 `(client_k,server_k)`를 함께 학습하고 양쪽을 집계한다. 우리는 여러 local encoder에서 오는 Prototype을 하나의 Server가 차례로 학습하고, 그 후 Client만 평균낸다. 이때 Server가 직전 local 특징에는 맞지만 평균된 Client 특징에는 맞지 않을 수 있다. W2도 논문 배치별 갱신과 다르다. 이 설명은 합리적인 가설이며 E에서 FedAvg 전후 정확도를 분리 측정하지 않았다.
3. **평균 Prototype에 대한 낮은 Loss가 개별 이미지 Loss를 보장하지 않는다.** 원본 class mean에 대한 분류는 클래스 내부 오차를 직접 학습하지 않는다. Feature-level에서는 같은 클래스 샘플들이 같은 Prototype 방향 Gradient를 `1/n_c`씩 받으며, 각 샘플 Client parameter Gradient는 Jacobian이 달라 같지 않다. CIFAR10의 위치/자세/배경이 다른 초기 spatial feature map을 평균내는 것은 Fashion-MNIST의 CNN 결과와 동일한 정보 보존을 보장하지 않는다. 실제 정보 손상/내부 분산 변화는 E에서 측정하지 않았다.

BN은 추가 후보지만 기존 v3 `.8:.2`에서 Dual BN의 last10 추가 효과는 .233%p였으므로 BN 하나로 모든 결과를 설명하지 않는다. 다른 고정 v7 모델에서 BN 재계산으로 +7.82%p가 관측된 것은 별도 조건의 증거다. E는 Server가 Prototype만 보는 새로운 조건이므로 E 자체의 BN 기여도는 따로 측정해야 한다. E final checkpoint는 당시 단기실험 정책에 따라 검증 후 폐기돼 현재 모델로 사후 BN 개입을 실행할 수 없다.

### 추론에 대한 정정과 범위

**개별 이미지 SD로 평가한 것 자체를 구현 오류라고 판단하지 않는다.** 논문은 Test 입력과 BN 경로를 상세히 설명하지 않으며, 일반적인 이미지 분류 목적에서는 정답을 모르는 개별 샘플을 평가해야 한다. 정답별로 Test 샘플을 묶어 Prototype을 만든 뒤 분류하면 정답이 추론 입력 구성에 들어간다. 학습 데이터로 만든 Prototype과 query 특징 거리로 분류하는 방식은 별도의 유효한 classifier 선택지지만, 논문이 그 방법을 사용했다고 확인한 것은 아니다.

따라서 학습 Prototype/평가 SD 차이는 성능에 영향을 줄 수 있는 가설이며, 앞선 대화의 설명만으로 E의 평가가 잘못되었다거나 ProtoSFL과 같은 손실이라고 해석하면 안 된다.

## 다음 비교의 우선순위

1. 기존 E를 보존하고, 동일 조건에 **ProtoCE + Global Prototype alignment**만 복구한 조건으로 누락된 Loss의 영향을 먼저 분리한다. 제곱L2/MSE 정의와 Gradient 기여도를 함께 기록하고 λ를 정한다. 이는 실험 제안이며 아직 구현·실행하지 않았다.
2. 그 Loss를 고정한 뒤 논문처럼 **Client별 Server와 양쪽 FedAvg**를 사용하는 대조를 둔다. Shared Server, W2, 데이터/배치 변경을 한 번에 섞어 원인을 판정하지 않는다.
3. 같은 고정 모델에서 FedAvg 전/후, 같은 BN 모드, Prototype/개별 SD의 성능을 교차 측정하고, 학습 데이터만으로 BN 재계산을 하는 진단을 분리한다. 이후에도 평균 압축 문제의 근거가 남으면 다중 Prototype 또는 소량 SD 보충을 검토한다.

현재 GPU0/1은 사용자 요청 FedOptima 작업에 사용 중이다. 이 분석에서 새 GPU 실행이나 대기큐 등록은 없으며 현재 학습 소스·체크포인트를 수정하지 않았다.

## 기존 E 표준 네 그림과 재현

기존 원시 결과의 네 그림을 보존한다: [라운드/정확도 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1289), [시간/정확도 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1290), [대표 round — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1291), [최대 Queue — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1292).

새 분석 그림은 [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1293) · [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1294)이며 기존 그림을 덮어쓰지 않았다. 모델 없는 분석 재현 명령:

```bash
docker exec -w /workspace/HSFL/src -e CUDA_VISIBLE_DEVICES= -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 hsfl-keepalive python results/20261108_protosfl_loss_audit/analyze.py
```
