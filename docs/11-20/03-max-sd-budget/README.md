# C·D 최대값 결합 비교

2026-11-20

사용자 요청으로 기존 곱셈 결합을 `r_i=max(a_i,b_i)`로 변경한 별도 실험이다. D0는 공통 b, D1–D3는 Client별 b_i다. 네 정책 모두 Mix80을 유지한다. 기존 완료 결과와 진행 중 HSFL 소스·입력은 보존한다.

권위 상태는 [status.json](../../../src/results/20261120_max_sd_budget/status.json)이다. 검증 시작은 본학습 시작·전체 완료를 뜻하지 않는다.

## 조건과 계산

- max(C,D0/D1/D2/D3)×seed42/43/44×fresh20R, 총12조건/240R. 각 seed의 네 정책은 먼저 3R×2batch smoke와 원시 감사를 통과해야 한다.
- Phase D의 ResNet18/CIFAR10/cut2, 10명×3000장, B128/마지막56, Dirichlet .1, Client/Server/Aux 모델·optimizer·FedAvg·FCFS·Mix80·gradient를 유지한다.
- 기존 seed42 독립 UL/DL trace를 전 조건에 공통 사용한다. C0–2 9–11/C3–6 45–55/C7–9 90–110Mbps, 방향·Client·round별 독립 추출/round 내 고정. Client1.5/Server20TFLOPS와 가상 FLOPs/FLOPS·bytes/Mbps 시계 유지. 평가·보고는 주 시간축에서 제외한다.
- C: `a_next=a*sqrt(T_min/T_i)`, [.1,1], 변화폭 .1, 복원 OFF. 공통 round 원점→Client 마지막 job 완료를 사용하며 R1 종료부터 갱신한다.
- D: D0 전역 고정 .5 / D1 Client 고정 .5 / D2 Client 현재 Otsu / D3 Client R1 Otsu 고정. 전체 원본 방문에서 threshold 초과 비율 p를 구해 raw=p+.2, EMA .3, [.2,1], 변화폭 .1, 복원 ON. D0만 p의 Client 평균을 사용한다.
- R1/R2 D=1이므로 max 결과는 전원1이다. C는 이때도 갱신한다. R3부터 R2 통계에 기초한 D 예산을 적용한다. 최종 비율의 실질 하한은 .2다. 매 배치 ceil(B*r)개 중 약80% top entropy+나머지 무작위 complement를 선택한다.
- `applied_budget`는 D 자체이며 최종 r과 구분한다. controller decisions에 현재 a/현재 D/현재 r/다음 r을 따로 저장한다.

## GPU와 검증

GPU0는 별도 HSFL 학습 중이어서 유휴 물리 GPU1 Quadro RTX 5000(16GB), UUID `GPU-029a0a4c-92bf-adf8-8c9f-2b082a20dd50`을 사용한다. 프로세스 없음·사용률0·메모리80%이상 여유의 strict guard를 유지하고 대상 UUID만 변경했다. 기존 A5000 결과와 물리 GPU가 달라 부동소수점에 따른 학습 차이 가능성이 있다. 물리 wall 성능은 비교하지 않으며 가상 서비스·통신 비용은 동일하다.

신규 모델 없는 제어5검사는 네 정책의 독립20R 재귀·warmup·max·D 예산 보존을 확인했다. 관리자는 기존 제어검사와 CUDA14 gradient/model/Adam 동등성·detached Aux·FedAvg 지속성, 실제 가상시계 smoke, 전체 raw logits/indices/shape/bytes/queue/시간·공통입력 감사를 순차 검증한다. 어느 단계든 실패하면 후속 차단하고 자동 재시도하지 않는다.

## 출력과 비교

- [별도 결과 묶음](../../../src/results/20261120_max_sd_budget/): 실제 저장은 `/mnt/data/sunmin/HSFL_results/20261120_max_sd_budget`, 논리 src/results symlink 유지.
- `main/seed{42,43,44}/D{0,1,2,3}/standard_plots/`: accuracy_vs_round, accuracy_vs_time, representative_round_timeline, maximum_queue_snapshot 각 PNG/PDF와 SHA manifest.
- `main/comparison/`: 네 max 정책의 3seed 평균·표본표준편차, TTA 도달수, 전송량, entropy/Otsu, 완료시간 차이·큐 진단.
- `baseline_comparison/`: max 정책과 해당 D 단독의 기존3seed 결과 비교. D0 패널에만 기존 곱셈 E(seed42 한 개)를 별도 표시하며 3seed 평균처럼 해석하지 않는다.
- [구현](../../../src/max_sd/controller.py), [제어검사](../../../src/max_sd/test_controls.py), [준비](../../../src/max_sd/prepare.py), [기존 결과 비교](../../../src/max_sd/compare.py).

checkpoint/재개·자동 재시도·완료 후 추가실험은 없다. 활성 frozen source/input은 수정하지 않는다.
