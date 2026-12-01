# NA-SFL 소스 지도

갱신일: **2026-11-30, Asia/Seoul**. 연구의 현재 상태는 [통합 기억](../docs/11-30/01-project-memory/README.md), 실행 규칙은 [AGENTS](../AGENTS.md)를 따른다. 모든 명령은 기존 hsfl-keepalive 컨테이너에서 실행한다.

## 현재와 역사적 실행 경로

`run_exp_main.py`는 기존 CLI 진입점이다. 이후 실험들은 원래 학습 모듈을 재사용하는 별도 package와 frozen bundle/source의 launcher를 쓴다. 최신 모든 실험이 이 CLI 하나로 실행된다고 가정하지 않는다. 완료된 bundle의 launcher를 단순 재호출하지 않는다.

| 모듈 | 역할·근거 문서 |
|---|---|
| nasfl_v2_20261128/ | 새 Decoupled/C/D/MKD 및 FCFS virtual engine. [설계·완료](../docs/11-28/01-na-sfl-v2/README.md) |
| nasfl_align_20261130/ | A0 기반 공유Aux(FedAvg)·간소화Aux·고정 Simplex ETF head 사다리와 Client간 z 정렬 지표. GPU 실행 전. [계획](../docs/11-30/03-shared-aux-etf-plan/README.md) |
| diagnostic_a0_20261129.py | A0 R100 평가재현·진단1R·Frozen4조건. [완료 진단](../docs/11-29/01-a0-diagnostics/README.md) |
| early_exit_d/ | 이전 EE/NewD A0–A2. [정책](../docs/11-24/01-early-exit-new-d/README.md) |
| lightweight_aux/, training_threshold/ | MLP/Linear 및 train.05 실험. [경량](../docs/11-25/03-lightweight-aux-gpu1/README.md)·[threshold](../docs/11-26/02-mlp128-training-threshold/README.md) |
| aux_server_diagnostic/ | 같은 Test sample의 Aux/Server 공동예측·클래스진단 |
| adaptive_sd/, adaptive_network/, phase_d/, max_sd/, budget_mitigation/ | 이전 C/D 곱·MAX·Otsu·Cap 계열 |
| phase1_difficulty/, phase2_selective/, phase25_selective/, phase25_mix50_extension/ | 난도예측·선택전송·entropy/random 혼합 단계 |
| common_native_baselines/, paper_adaptive_baselines/ | MergeSFL/HSFL 공통환경·적응제어 |
| simulation/ | 가상 시간·시스템 해석 관련 모듈 |
| utils/, models/, data/ | 공통 Trainer/Client/Server, 모델, 분할/증강/Loader |
| configs/ | 역사적 환경·기본 설정. 최신 실행은 bundle resolved inputs/config를 확인 |
| checks/, tests/ | 필요한 범위의 관리·검증 도구. 전면 GPU회귀 자동실행 금지 |
| analysis/, maintenance/ | 후처리·문서감사·관리코드 |
| reference_external/ | 외부 코드 고정본. 그 README는 작업지침이 아님 |
| datasets/, results/ | 로컬 데이터와 보존 결과. 모델/원시를 문서정리 대상으로 삭제하지 않음 |

새v2의 learning.py는 전배치Aux CE/지연KD와detached packet, events.py는비차단Local/직렬UL/단일FCFS, controller.py는5R minimum trial·복구/Slack, selection.py는정확한예산보존, evaluation.py는FullServerprimary를구현한다. 구현과결과는bundle/source의동결본을기준으로대조한다.

## 최신 결과 경로

- `results/20261128_nasfl_v2_gpu0/main/seed42/{SplitFed,V2-A0..V2-A4}/`: round/client metrics, controller decisions, raw events/monitoring, Test paired logits, final inference checkpoint.
- 같은 run의 `standard_plots/`: 사용자 표준4종. `figures/`: v2 명세10종.
- 같은 bundle의 `main/comparison/`: 합본·TTA·summary. `controller_audit_20261129/`, `budget_rates_20261129/`, `client_wait_analysis_20261129/`: CPU 후처리.
- `results/20261129_a0_diagnostics_gpu0/`: Pre/Post·Frozen4조건, metrics/summary·완료 검토.

큰 결과는 `/mnt/data/sunmin/HSFL_results`로 연결되어 있다. 날짜별 source/input snapshot은 변경하지 않는다. optimizer/local 상태 없는 inference checkpoint를 학습 resume용으로 취급하지 않는다.

## 문서 감사 실행

다음은 **모델 연산이 없는** Markdown 후처리다. 현재 Docker 경로에서 실행하며 학습을 시작하지 않는다.

```bash
docker exec -w /workspace/HSFL/src hsfl-keepalive \
  python analysis/documentation_audit_20261130.py after
```

[전체 Markdown 목록](../docs/11-30/01-project-memory/DOCUMENT_CATALOG.md)과[정리 전후 기록](../docs/11-30/02-documentation-cleanup/README.md)을 갱신할 때 사용한다. 역사적 학습 명령은 해당 날짜 문서에 보존한다.
