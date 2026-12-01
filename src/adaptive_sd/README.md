# Adaptive SD v1

이 패키지는 기존 Phase2.5 학습을 유지하고 라운드별 전송량만 제어한다. 검증된 최종 동결 사본은 `results/20261118_adaptive_sd_v1/recovery_02/source`이며 원root.failed/recovery01.failed는CPU감사·보고실패의보존된이력이다. 두분석파일만고쳤고학습/Controller/Optimizer/FCFS는같다. CPU32/CUDA14·각3R기능검증·90그림은통과했으며본학습·TTA효능입증과구분한다. 기존 Phase1/2/2.5와 모델·원시·그림은 보존한다.

`controller.py`: 독립 TimeBalancer/GlobalBudget과 불변 RoundPlan. 모든 Client의 round t 관측을 확인한 뒤 t+1 계획에만 반영한다. `selection.py`: 동적 ceil(rB), half-up Entropy 수, 기존 Mix80/Entropy/Random RNG 스트림. `client.py`: 기존 SelectiveClient를 상속하고 선택 부분만 교체한다. `train.py`: 기존 FCFS/Adam/FedAvg/독립Aux 상태를 재사용한다. `telemetry.py`: 전체 방문 Entropy와 completion/queue-free/sync-wait를 구분한다.

기본 η는 명세10절 초기 Config의 **.5**를 사용한다(5절의1과 구분). `max_a_change_per_round=.1`, `time_ema_alpha=1`(옵션 제공), 계수 복원은 OFF, `budget_ema_alpha=.3`, b 변화폭 .1, 예산 복원 ON이다. Raw/EMA/clipped/safety/applied는 각각 기록한다. 초기 계수에서도 변화폭 제한을 적용하므로 안전장치를 끈 수식값과 다를 수 있다. 기본 수식 자체는 계수를 늘리지 못하며 옵션 `allow_factor_recovery`를 켠 경우에만 하한 반복+가장 빠른 시간 근처 조건에서 제한적으로 복원한다. 이 복원도 휴리스틱이다.

R1은100%, R2는b1과시간보정a, R3는R2의불확실성비율로b를갱신한다. 예산EMA는첫활성업데이트에서초기화한다. 활성전통계를숨은EMA로누적하지않는다. 불확실성은전체원본SD의pre-step H/log10>τ 방문수비율이며Client별p의단순평균+ρ다. 하한/반올림으로실제전송률은연속계획과다를수있다.

기존 Phase2.5는network/compute OFF라 기본 Smoke도OFF다. 이때Controller피드백은원래round-origin wall time만사용하고 가상시간/TTA는null·미측정으로표시한다. 실측GPU시간을TFLOPS로정규화하거나8192·sleep를쓰지않는다. Queue는수신완료→서비스대기이고sync-wait는마지막Client완료와해당Client완료의차이며전체Clientidle이아니다. Server서비스idle도물리GPUidle이아니다. FedAvg와논리모델전송량을분리하고NetworkOFF의모델전송시간은미측정이다.

선택적 `--system-json`은실제학습을기존virtualFCFS사건순서에연결한다. `virtual.py`/바이트동일한기존`reference_engine.py`를사용하며사후wall로그재생으로학습정확도에가상시간을붙이는방식이아니다. 명시적ResolvedResNet18비용·10개TFLOPS·UL/DL·propagation만받고실제모델/Aux와metaFX비용일치를검증한다. 공급된기존설정은`from_existing_config(config,links)`로복사할수있고OFF설정이나VGG/100명설정은자동대입하지않는다. 전체Aux연산은upload전에직렬계상하는보수적추가가정이다. nativewall의Aux/Server겹침을정밀재현한다고주장하지않는다. 구조계수의제외항목(CE/softmax·선택·복사등)도기존profile관례를따른다.

기본 모델학습은 GPU0만 사용한다. CPU에서는모델없는Controller/선택/시간산술·메타구조검사만하며 모델수치대조/Smoke는CUDA만사용한다. 가상실행기검증의unit비용은callback기계적검사fixture이며물리환경·TTA측정이아니다. 실제virtual시스템조건에서장기학습·TTA비교는이번짧은기능검증완료와구분한다.

```bash
# 모든 명령은 기존 hsfl-keepalive /workspace/HSFL/src 안에서 실행
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider adaptive_sd/test_controls.py

# 동결 bundle의 기본 본학습 설정은20R. 명시적 실행 시만 사용한다.
CUDA_VISIBLE_DEVICES=GPU-7d535c37-129f-638e-71e0-06eeae4751f5 PYTHONDONTWRITEBYTECODE=1 \
python results/20261118_adaptive_sd_v1/recovery_02/source/adaptive_sd/run_exp_main.py train \
  --variant E --output results/YYYYMMDD_fresh_output/proposed

# 짧은 기능검증: R3의전역예산활성화를보기위해명시적으로3R
CUDA_VISIBLE_DEVICES=GPU-7d535c37-129f-638e-71e0-06eeae4751f5 PYTHONDONTWRITEBYTECODE=1 \
python results/20261118_adaptive_sd_v1/recovery_02/source/adaptive_sd/run_exp_main.py train \
  --variant E --smoke --rounds 3 --output results/YYYYMMDD_fresh_smoke/proposed
```

본학습기본20R/사용자명시round override는지원하지만이번관리자는수치검증과A~G 각3R×2batch/client Smoke만실행한다. τ1의별도E_budget_stress는p0을강제로만들어R3의b감소를검증하는기능fixture이며튜닝결과나성능정책으로취급하지않는다. 30/40/45% TTA목표는기존Full SD의모든seed에서20R내도달한값을사전에택한것이나virtualOFF일때TTA는계산하지않는다. Checkpoint저장·재개는미지원이다.
