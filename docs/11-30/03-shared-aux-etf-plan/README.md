# 공유 Aux + 고정 Simplex ETF head: 코드 계획과 실행 후보

작성일: **2026-11-30, Asia/Seoul**. 상태: **코드 작성·CPU 검증 완료, GPU 실행 전(사용자 승인 대기)**. 이 문서는 실행 지시가 아니다.

## 목적과 가설

Phase 1 목표는 A0(Server Gradient 없음·Full SD·C/D/MKD 없음)의 Full-Server 정확도 회복이다. 가설: Client마다 독립 Aux가 "번역기"처럼 Client별로 어긋난 Cut-layer z를 흡수해서, Local-Only는 높지만 공유 Server는 서로 다른 z를 동시에 배워야 한다. 모든 Client가 **같은 Aux(FedAvg)** 와 **같은 고정 분류 기하(Simplex ETF)** 를 쓰면 z 자체가 정렬되고, Server도 같은 ETF를 쓰면 목표 공간이 공유된다. 아직 검증되지 않은 가설이다.

## 실험 사다리 (모두 seed42, Full SD, C/D/MKD 없음)

| 이름 | Aux | Aux head | Aux FedAvg | Server head | 분리하려는 것 |
|---|---|---|---|---|---|
| AL-A0 | MLP128(Client별) | Linear | X | fc 512→10 | v2 A0 재현 + 정렬 지표 기준선 |
| AL-AuxAvg | MLP128 | Linear | O | fc | 공유(FedAvg) 효과만 |
| AL-Med | Medium | Linear | O | fc | Aux 축소 효과 |
| AL-Med-ETF | Medium | 고정 ETF | O | proj+같은 ETF | ETF 공유 효과(주 제안) |
| AL-Tiny-ETF / AL-Small-ETF / AL-MedP2-ETF | Tiny/Small/Medium-pool2 | 고정 ETF | O | proj+ETF | Aux 크기 sweep |

Aux 구조: Tiny=`GAP→Linear(128→512)`, Small=`Conv1×1(128→256)→BN→ReLU→GAP→Linear(256→512)`, **Medium=`Conv3×3 s2(128→256)→BN→ReLU→GAP→Linear(256→512)`**, Medium-pool2=GAP 대신 2×2 평균풀링→Flatten(1024)→Linear(1024→512).

## 설계 결정 (원논문/우리 설정 차이 포함)

- **ETF**: K=10, d=512. `M=√(K/(K−1))·U(I−11ᵀ/K)`, U는 seed 고정 Gaussian의 QR. 한 번 만들어 `inputs/simplex_etf.pt`에 저장하고 Aux와 Server가 같은 행렬을 쓴다. 고정 buffer라 FedAvg·전송량에서 제외한다.
- **ETF logits**: `s·⟨h/‖h‖, m_k⟩`, s는 학습 가능한 log-scale(초기 10). FedETF처럼 정규화와 temperature를 둔다. s=1이면 CE 하한이 약1.37로 학습이 막히므로 초기값을 10으로 했다(최적 CE 하한 약1.4e-4). Aux의 s는 FedAvg되고 Server의 s는 Server 고유다.
- **Server ETF**: ResNet avgpool 출력은 ReLU 뒤라 음수가 없다. ETF 꼭짓점은 음수 성분이 있으므로 그대로 정규화하면 정렬 상한이 생긴다. 그래서 `fc(512→10)`을 `Linear(512→512) projection + 같은 ETF`로 바꾼다(FedETF의 projection layer와 같은 이유). Server 파라미터 +257,527개.
- **Aux FedAvg**: Backbone과 같은 sample 가중치, BN 통계 포함. 매 라운드 Aux Adam을 Backbone처럼 reset한다. v2 A0는 Aux Adam을 유지했으므로 AL-AuxAvg는 "공유+optimizer reset" 두 변화를 함께 가진다. 모든 FedAvg 방법은 같은 Aux 초기값에서 시작한다(MLP128은 client0 초기값 공유, 새 구조는 별도 RNG stream).
- **재현성**: 새 모듈은 fork한 RNG에서 만들어 데이터·증강 RNG를 v2 A0와 같게 유지한다. AL-A0 smoke(3R)가 v2 smoke V2-A0의 round 지표와 정확히 같아야 다음 단계로 간다(launch가 검사).
- **시간 모델**: Aux FedAvg는 기존 1회 model upload+broadcast+평균에 Aux state 바이트·원소를 더한다. Aux FLOPs/params는 방법별 `system_<method>.json`에서 바뀐다. 정렬 지표 probe와 Test 평가는 가상시간에서 제외한다.

| 방법 | Aux 파라미터 | Aux 상태 MiB | Aux forward MFLOP/sample | R100 trace 기준 집계시간 증가 |
|---|---:|---:|---:|---:|
| AL-A0 | 4,195,722 | 16.01 | 8.39 | 0 |
| AL-AuxAvg | 4,195,722 | 16.01 | 8.39 | +29.67초 |
| AL-Med | 432,138 | 1.65 | 38.17 | +3.06초 |
| AL-Med-ETF | 427,009 | 1.63 | 38.17 | +3.02초 |
| AL-Tiny-ETF | 66,049 | 0.25 | 0.18 | +0.47초 |
| AL-Small-ETF | 164,865 | 0.63 | 17.64 | +1.17초 |
| AL-MedP2-ETF | 820,225 | 3.13 | 38.96 | +5.80초 |

Medium은 파라미터가 MLP128의 약 1/10이지만 conv 때문에 FLOPs는 약 4.5배다. Client forward(578 MFLOP/sample)에 비하면 약 5% 증가다.

## 새 지표: Client 간 Cut-layer 정렬 (진단 전용)

Test에서 class별 100장씩 고정 1000장 probe를 뽑는다. 매 라운드 **FedAvg 직전** 10개 Local Backbone이 같은 probe를 인코딩하고 `v=AvgPool4×4(z)`(2048차원)를 쓴다.

- `misalignment_ratio` = 같은 class의 Client 간 평균 거리 / class 중심 간 평균 거리 (scale 무관, 주 지표)
- `same_class_inter_client_cos`, Client별 consensus 거리 비율
- `server_on_local_accuracy` = 현재 Server를 각 Local Backbone의 z에 적용한 probe 정확도 (평균·최소)
- FedAvg 직후 Global Backbone의 class 내/간 scatter와 비율

이 값은 기록만 하며 학습·Controller·종료 결정에 쓰지 않는다. 출력: `alignment.csv`, `alignment_client.csv`, `round_metrics.csv`에 두 열 추가.

## 코드 위치와 기존 결과 보존

`src/nasfl_align_20261130/`: `config.py`(사다리), `modules.py`(ETF·Aux·Server head), `system.py`(방법별 시간 입력), `alignment.py`, `aux_fedavg.py`, `train.py`(v2 train에서 위 변경만 추가), `prepare.py`(새 bundle), `launch.py`(smoke→main 순차, GPU0 admission), `tests.py`(CPU). `nasfl_v2_20261128/`과 기존 결과는 수정하지 않았다. prepare는 v2 동결 source를 SHA 확인 후 복사하고 v2 A0 원시를 protected 목록에 넣는다.

CPU 검증(2026-11-30, 컨테이너, `CUDA_VISIBLE_DEVICES=`): `pytest nasfl_align_20261130/tests.py` 8 passed. ETF Gram 대각 1·비대각 −1/9·열합 0, meta 장치 모양·파라미터 수, 방법별 바이트, 합성 데이터에서 정렬 지표 방향, probe 균형, AL-A0 설정이 V2-A0와 같음을 확인했다. GPU 학습·평가는 하지 않았다.

## 아직 하지 않은 것과 한계

- bundle 준비(prepare)와 GPU 실행은 승인 전이라 하지 않았다. 실행 시작일로 bundle 이름을 정한다.
- 단일 seed다. ETF 초기 scale 10은 사전 지정값이며 Test로 고르지 않았다.
- Aux만 ETF, Server만 ETF 같은 추가 분리 조건은 사다리에 없다.
- v2 결과 요약 report(`single`)는 새 학습 종료 시 자동 실행하지 않는다. 표준4 그래프와 정렬 그래프는 결과가 나온 뒤 별도 후처리로 만든다.
