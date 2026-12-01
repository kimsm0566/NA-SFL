# Network-aware SD ratio optimization

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


작성일: 2026-11-07 (Asia/Seoul). 구현 및 검증 진행 중.

## 사용자 수정 반영 — 현재 적용할 식

후속 사용자 지시에 따라 Fast 종료시간 대신 **동일 네트워크 시나리오의 기존 q_min Round Completion Time**을 기준으로 변경했다.

`T_base(ω) = max_i T_i(q_base;ω)`.

`max sum_slow sum_batch ceil(q_i*B_ik)` subject to `max_i T_i(q;ω) <= 1.03*T_base(ω)` for every configured `ω`.

예측모델이 결정적이고 q_min 후보가 포함되므로 baseline은 항상 feasible이다. 이는 실제 실행시간 보장이 아니라 동일 모델 내부의 성질이다. 동일 최대 정수 전송량은 최악 시나리오의 `abs(max_slow completion - max_fast completion)`가 작은 후보, 그다음 최악 Round Time/최대 Queue 대기/비율 벡터 순서로 결정한다.

기본 Ω는 nominal, UL low/high, DL low/high, 모든 링크 low/high, Fast-high·Slow-low와 반대, 독립 seeded2조합의 **11개**다. Config의 네트워크 기준 속도와 variation을 사용한다. Candidate와 baseline에 같은 Ω를 사용하며 실제 미래 round trace를 보지 않는다. R1 관측 rate 대비 scenario rate의 비율로 affine byte slope만 스케일하고 고정 비용·수신 꼬리 지연에 RTT를 다시 더하지 않는다. R2 이후 q는 바꾸지 않는다. 이후 보고의 예측·baseline budget은 해당 round에 설정된 실제 rate를 같은 고정 모델에 입력해 계산한다(재학습/재최적화 아님).

수정 사본은 `src/results/20261107_sd_ratio_round_budget/working_source/`다. 아래 Fast 기준 수식과19:12 실행은 수정 전 이력이다. 수정 전 GPU1 supervisor458838/child458839는 사용자 수정 직후 종료·GPU1 해제를 확인했다. 이전 B는3R까지 완료한 원시 결과를 보존하며 C/A는 시작하지 않았다. 그 실행의15%는 새 식의 선택 결과로 사용하지 않는다.

새 비교는 같은 A/B/C 각각fresh5R, B→C→A이며 B/C는 새 q계획을 공유한다. 100R 자동실행은 없다. [새 상태 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1147)를 우선한다.

수정 소스175/관리7개를 동결하고 제어87개+관리2개·GPU1 표적검사 재실행·독립 검토를 통과했다. 새 supervisor **463419**/첫 child**463420**으로 GPU1에서 fresh B5R를 시작했다. 원래166/GPU0재실험167/수정전174는 보존한다. [시작 전 검증 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1148).

```bash
docker exec -d -w /workspace/HSFL/src/results/20261107_sd_ratio_round_budget \
  -e CUDA_VISIBLE_DEVICES= -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=2 \
  hsfl-keepalive bash -c 'set -o noclobber; python -u supervise.py > supervisor.log 2>&1'
```

현재 수정 실행의 최초 명령이며 중복 실행하지 않는다. 설정은 묶음의 `inputs/B_ratio_uniform.yaml`, `C_ratio_stratified.yaml`, `A_fixed10.yaml`이다. `sd_ratio_optimization.scenario_mode: finite_robust`, `scenario_random_count: 2`가 기본11개Ω를 구성한다. `nominal_only`는 별도 opt-in 비교에만 쓰며 기본 검증에는 적용하지 않았다.

## 설계와 수식 검토

사용자 명세: `/home/sunmin/.codex/attachments/38b5ddbe-4353-49de-b036-91e7be0ca3ee/붙여넣은 텍스트.txt`.
원래 v6 Proto+SD10%/W2/DualBN/.8SD+.2(ProtoCE+.1MSE), 현재 FLOPs pacing와 ±10% Mininet을 보존한다.
canonical166 및 GPU0 재실험의 frozen167 소스는 수정하지 않고 별도 작업 사본만 사용한다.

1. 목적은 실제 정수 전송수 `sum_i sum_k ceil(q_i B_ik)` 최대화다. `N_i q_i`는 연속 근사다. q=.1/B128은13, B56은6; 새 모드는 ceil, 기존 round-half-up은 불변이다.
2. `T_ref=max_fast T_i(q_base)`와 budget=`1.03*T_ref`는 고정한다. 전체 후보를 검사하고 feasible 후보가 없으면 이를 명시하고 모든 Slow를 q_min으로 유지한다. baseline 위반만으로 전역 infeasible을 단정하지 않는다(FCFS 비단조성). 기존 round 전체 시간을 기준으로 삼는 별도 정의로 조용히 교체하지 않는다.
3. R1 한 조건만으로 임의 q의 서버 시간을 식별할 수 없다. 같은 GPU/모델/Loss/DualBN/FP32를 쓰는 모델 사본의 SD 개수·Prototype 개수별 서버 F/B/Adam calibration을 추가하고 원래 모델·RNG·BN/Adam을 변경하지 않는다. 실측 lookup 보간, 관측 범위 밖은 경고한다. R1 측정과 이 비용, solver wall 모두 TTA에 포함한다.
4. 통신은 `send_start -> send_return`의 Sender 점유시간에 비음수 affine `seconds_per_byte*wire_bytes+fixed_seconds`를 적합하고, `send_return -> full_frame_receipt` 꼬리 지연을 방향별로 분리한다. 프레임 지연의 근사이며 무선 PHY 점유시간이 아니다. 별도 RTT를 중복 가산하지 않는다. 실제 수신 대기 시작에는 server queue가 섞이므로 그것을 DL active로 쓰지 않는다. payload/header/serialization을 별도로 기록한다. byte slope 식별 실패는 관측 goodput/절편0으로 명시 fallback하며 무한 전송률을 쓰지 않는다.
5. event simulation은 기존 `simulation.engine.simulate_round(v6)`를 재사용한다. 실제 측정한 Client phase wall/padding 및 Server service wall을 사용하며 TFLOPS 목표를 다시 더하지 않는다. Slow 서비스는 `R1 실측 full 서비스 × copy의 m처리시간 / copy의 B처리시간`으로 고정 anchor를 맞춘다. Fast는 SD만 wire 전송하고 서버에서 Proto 생성, Slow는 SD+Proto/두 gradient를 전송한다. 전체 client 간 FCFS 간섭과 최종 backward/Adam까지 포함한다. lookup이 학습 중 GPU 간섭 변화를 정확히 예측한다고 주장하지 않는다.
6. ±10% 고정계획의 3%는 calibration 기반 예측 제약이고 미래 실제 시간 보장이 아니다. R1 모델 재현 오차와 이후 실측 오차/제약 위반을 숨기지 않는다. q는 R2부터 고정하고 재최적화하지 않는다.
7. Class-aware는 각 class 한 개+잔여 capacity에 largest remainder. m<C는 least-recently-covered class 우선/seeded ties, 중복 없이 정확히m. CE sample weight=`n_c/(B*m_c)`; 누락 class가 있으면 관측 mass만 반영하고 재정규화하지 않는다. 이때 완전한 비편향성을 주장하지 않는다. BN 때문에 full-batch gradient 동등성도 주장하지 않는다.

## 구현 접근

독립 training engine을 새로 만드는 방법은 기존 W2/gradient/TCP 의미를 재검증해야 하므로 제외한다. 단순 client별 시간식은 shared FCFS와 중첩을 무시하므로 제외한다. 기존 실행기와 검증된 이벤트 엔진에 opt-in policy/controller를 연결한다. 사용자 명세의 구현 요청을 승인 범위로 삼으며 별도 배포/100R는 수행하지 않는다.

기능은 `src/results/20261107_sd_ratio_optimization/working_source/`에 둔다. 새 ratio 모듈은 정수예산/층화/가중 CE, calibration/예측, discrete search/controller로 나눈다. 기존 runtime에는 config·선택·CE·round hook만 opt-in으로 연결한다. 전송 metadata의 sample_ratio는 정확한 m/B를 담아 기존 typed frame과 호환하며 요청한 q는 별도 optimized_q로 기록한다. 전체 batch Prototype과 1/n_c, 두 batch 1/2, Server job당1/Client group당1 Adam은 그대로다.

## 검증 범위

순수 제어/수식 tests → GPU1 가중 CE/VJP 표적 검사 → 실제 Mininet A/B/C 각5round. 실행 순서는 새 경로를 먼저 확인하는 **B→C→A**다. B R1 전원 full SD/calibration/solver, C는 B의 동일 q 계획 재사용하되 자체 full-SD R1 측정도 기록한다. 전원10×3000/B128+last56/seed42/새 FLOPs/±10%를 유지한다. A는 기존 고정10% uniform 경로다. 세 조건 모두 임시 검증모델만 finite/hash 검사 후 삭제하고 기존 모델 대장은 유지한다. 100round 자동 실행은 없다.

예측은 full wire metadata 크기를 포함한다. lookup/CPU calibration 오버헤드는 별도 기록하고 실제 elapsed TTA에는 포함한다. Test 데이터는 학습, calibration 입력 선정, ratio 선택에 사용하지 않는다. calibration source는 R1 train job의 class count/동일 dtype/shape만 사용한다.

완료 수치·명령·변경 목록·보존 감사는 검증 후 여기에 추가한다.

## 구현·실행 진행 기록

19:12 KST supervisor458838/첫 child458839로 GPU1 UUID`GPU-029a0a4c-92bf-adf8-8c9f-2b082a20dd50`에서 B5R를 시작했다. 이 시각은 완료를 뜻하지 않는다. [실시간 status — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1149)를 우선한다.

격리 사본174개에 기존6파일(config/pipeline/prototype/trainer/Proto artifact/DES)을 opt-in 변경하고 새3모듈·4검사파일을 추가했다. `source_sha256.json`174개와 `management_sha256.json`6개는 실행 중 변경하지 않는다. 기존 canonical166과 GPU0 frozen167은 불변이다. CPU 수식·제어·실제socket framing·설정·FLOPs 관련83개와 GPU 단일 표적 검사(CE/gradient/q1/1/n/동일그래프두분기/groupmean/한Adam)가 통과했고 독립 검토에서 차단 문제는 없었다. 실제 copy-calibration의 live state/RNG 보존은 R1 경로에서 추가 검증한다.

```bash
docker exec -d -w /workspace/HSFL/src/results/20261107_sd_ratio_optimization \
  -e CUDA_VISIBLE_DEVICES= -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=2 \
  hsfl-keepalive bash -c 'set -o noclobber; python -u supervise.py > supervisor.log 2>&1'
```

위는 이미 실행한 최초 명령이다. 중복 실행하지 않는다. 내부 자식은 같은 기존 `working_source/run_exp_main.py --config ../inputs/<조건>.yaml`을 호출하며 A/B/C 각fresh5R이고 검증용 checkpoint를 폐기하는 `smoke_test:true`를 YAML에 명시한다(CLI `--smoke-test`의2R cap을 쓰지 않는다). 실패시 다음 조건을 시작하지 않는다. 입력·실행소스·관리자/보고서 SHA는 결과 폴더에 보존한다.
