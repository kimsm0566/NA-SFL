# v3 Loss/BN 조건부 실험 구현 계획

> 2026-11-30 문서 정리. 역사적 구현 계획: 이 파일은 작성 당시의 계획이며 현재 실행·위임 지시가 아니다. 현재 범위는 [연구 기억](../../11-30/01-project-memory/README.md)을 확인한다.


사용자가 첨부 명세에 따라 구현과 실행을 요청했다. 기존 단일 `run_exp_main.py`를 확장하고 GPU1에서 A→Freeze→Dual을 순차 실행한다. 별도 학습 프레임워크/실행 파일을 만들지 않는다. 결과 경로는 프로젝트 날짜 우선 규칙에 맞춰 `src/results/20261104_v3_bn_loss_conditional_seed42/`로 한다.

## 설계

- Stage A는 기존 공통 BN·Fast0.8/0.2만 바꾼100round다. 기존 v3의 동일 초기값·분할·GPU1 UUID·네트워크 시나리오와 비교한다.
- 91~100round 원시 정확도10개를 Decimal로 평균해 엄격한 `>`로 분기한다. 유효하지 않은 결과는 중단하며 0.5/0.5로 대체하지 않는다. 결정 JSON에 수치·Boolean·원시10개·파일 hash를 기록한다.
- BN Freeze는 Prototype forward의 BN training flag만 일시적으로 false로 바꾸고 반드시 복원한다. gradient는 유지한다.
- Dual BN은 기존 BN affine/optimizer parameter를 공유한다. 기존 model buffer는 SD domain으로 유지하며 별도 Proto mean/var/counter를 controller에서 관리한다. Proto forward 동안 참조만 교체하고 복원해 SD buffer와 원본 모델 초기 hash를 보존한다. 두 domain은 server extra checkpoint state에 포함한다.
- 기본 shared 정책은 기존 state/수학/RNG 경로를 유지한다. 새 정책은 v3만 허용하고 v4 혼용을 거부한다. SD 평가에는 항상 SD buffer를 사용한다.
- 각 Job의 loss 항·BN forward/update 수·첫 SD 전 Proto 여부, round별 두 domain 통계, checkpoint/평가 domain을 기록한다. 모든 조건에서 한 Job 한 backward/step이다.
- 기존 지표/config/snapshot은 변경하지 않고, 최종 모델은 기존 실험별1개/전역 최신5개 보관 정책으로 관리한다. 기존 v3 기준 모델은 이번 세 조건 이후에도 최신5개에 포함된다.

## 작업

1. [x] `tests/test_na_sfl_bn_cpu.py`: Freeze 모드 복원/버퍼 불변/gradient, Dual buffer 격리/공유 affine/round-trip/SD eval 및 예외 복원을 먼저 실패로 확인한다.
2. [x] `utils/na_sfl_bn.py`를 구현하고 `na_sfl_prototype.py`, config/CLI, trainer checkpoint·로그에 연결한다. shared trace의 수학적 동일성도 검사한다.
3. [x] `tests/test_na_sfl_bn_experiments_cpu.py`: 엄격 비교·동점·고정밀도·미완료/NaN 거부·조건별 기준선 선택·순서 검사를 먼저 작성한다.
4. [x] `utils/na_sfl_bn_experiments.py`와 기존 CLI dispatch를 추가해 baseline 검증, A 우선 실행, 결정 저장 후 Freeze/Dual 실행 및 통합 CSV/그래프를 구현한다.
5. [x] 전체 CPU 회귀/합성 흐름 Smoke·CLI를 기존 컨테이너에서 검증하고 독립 코드 검토를 받는다. GPU 회귀 suite/별도 ResNet GPU 검증 실행은 하지 않는다.
6. [x] 소스/config를 동결하고 실제 GPU1 Stage A100round를 시작한다. 첫 실제 round로 표본·update·BN·TCP 진행을 확인한다. 이후 Python/YAML은 수정하지 않는다.
7. [x] 관리 프로세스가 A 정상 완료를 확인해 자동 분기하고 두 BN 조건을 각각 새 초기값으로100round 실행했다. 2026-11-04 12:06 KST 전체 정상 완료. A62.22>기존57.54로 두 BN 모두0.8:0.2를 선택했다. 마지막10round 평균은 Freeze37.246/Dual62.453%이며 표·그래프·보관 문서와 CPU 완료 감사를 저장했다.

## 검토 초점

1. 두 forward의 backward 전에 BN buffer 참조를 복원해도 autograd/optimizer affine 공유가 유지되는지 검사한다.
2. Proto가 첫 SD보다 빨리 도착해 Freeze 초기0/1통계를 쓰는 경우와 예외 발생 시 모드/참조 복원을 검사한다.
3. Checkpoint에서 Proto/SD buffer 누락·음수분산·정책 불일치 및 평가 domain 복원을 검사한다.
4. 마지막10round가 누락/중복/비유한/동점인 경우와 57.54 표시 반올림 경계에서 잘못된 분기를 방지한다.
5. GPU UUID/초기값/분할/속도표 불일치, A의 비정상 종료, 기존 결과 폴더 충돌 시 후속 BN 실험을 시작하지 않는다.

## 검증 경계

CPU 검사는 작은 합성 모델을 이용한 계약·수학·프로토콜 검사이며 연구 정확도 결과가 아니다. 실제 ResNet/CIFAR 학습은 요청된 GPU1 본 실험에서만 수행한다. 기존 기준선과 새 source snapshot은 구분하고 변경 파일/hash와 설정 차이를 남긴다.
