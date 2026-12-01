# NA-SFL 문서 목차

갱신일: **2026-11-30, Asia/Seoul**. 현재 상태와 과거 기록을 구분한다. 날짜 문서의 시작 로그는 새 실행 지시가 아니다.

## 먼저 읽기

- [연구 기억·현재 상태](11-30/01-project-memory/README.md)
- [어떻게 생각이 바뀌었는가](11-30/01-project-memory/RESEARCH_HISTORY.md)
- [방법·환경·평가·시간 정의](11-30/01-project-memory/METHODS.md)
- [완료 실험·원시·그래프](11-30/01-project-memory/EXPERIMENTS.md)
- [가설·미해결 문제](11-30/01-project-memory/OPEN_QUESTIONS.md)
- [운영 규칙](11-30/01-project-memory/OPERATIONS.md)
- [기존 문서와 채팅 대조](11-30/01-project-memory/COVERAGE.md)
- [전체 Markdown 목록](11-30/01-project-memory/DOCUMENT_CATALOG.md)

## 최신 작업: 완료 상태를 기준으로 읽기

| 날짜 | 주제 | 상태·읽을 내용 |
|---|---|---|
| 11/30 | [공유 Aux+ETF 코드 계획](11-30/03-shared-aux-etf-plan/README.md) | 코드·CPU검증 완료, GPU 실행 승인 대기 |
| 11/30 | [문서·하네스 정리](11-30/02-documentation-cleanup/README.md) | 변경 전후 목록·원문 보존·역사 링크 한계 |
| 11/29 | [A0 표현·집계·순서 진단](11-29/01-a0-diagnostics/README.md) | 진단1R+Frozen4조건 완료,11/30 재검토 |
| 11/29 | [C 정체 원인 감사](11-29/02-controller-audit/README.md) | 감소/유지/복구·Loss·100%후idle |
| 11/28 | [새 NA-SFL v2](11-28/01-na-sfl-v2/README.md) | SplitFed+A0–A4 각100R 완료·FullServer 저하 |
| 11/26 | [학습threshold .05](11-26/02-mlp128-training-threshold/README.md) | GPU0 100R 완료·비용증가·추론기여 |
| 11/26 | [추론threshold 비교](11-26/01-mlp128-inference-threshold/README.md) | 기존 paired logits 사후진단 |
| 11/25 | [경량Aux](11-25/03-lightweight-aux-gpu1/README.md) | MLP/Linear100R·Residual재사용 |
| 11/25 | [Aux/Server joint·클래스](11-25/02-aux-server-diagnostic/README.md) | 100R paired 진단완료 |
| 11/24 | [EE평가·NewD](11-24/01-early-exit-new-d/README.md) | A0/A1/A2 총300R 완료 |

## 연구 흐름별 원문

- 난이도 예측: [Phase1](11-15/02-phase1-aux-difficulty/README.md) → [Phase2](11-15/03-phase2-selective-sd/README.md) → [Phase2.5](11-15/04-phase25-entropy-mixing/README.md) → [Mix50 추가seed](11-16/01-phase25-mix50-seeds/README.md).
- 이전 예산 제어: [Adaptive SD](11-18/01-adaptive-sd-v1/README.md) → [현재네트워크 A–G](11-18/02-adaptive-sd-network/README.md) → [D0–D3](11-19/01-phase-d-budget/README.md) → [MAX](11-20/03-max-sd-budget/README.md) → [Cap15/10](11-21/04-budget-straggler-mitigation/README.md).
- Baseline: [공개코드 우선](11-20/02-code-first-paper-runs/README.md), [공통환경 고정제어](11-21/02-native-baselines-alpha01/README.md), [적응제어](11-21/03-paper-adaptive-baselines/README.md), [Cap과 비교](11-22/01-cap10-gpu1-comparison/README.md).
- 시간·네트워크: [A5000 반복계측](11-14/04-a5000-server-timing/README.md), [가상시간 학습](11-14/05-virtual-time-learning/README.md), [네트워크 조사](11-14/09-network-heterogeneity-review/README.md), [PipeSFL 기준](11-14/13-pipesfl-environment/README.md).
- 초기 NA-SFL: [v1–v5](11-05/01-na-sfl-v1-v5-comparison/README.md), [v6 흐름](11-06/03-v6-queue/README.md), [v7 표현](11-07/07-v7-feature-representation/README.md).
- 더 이전 역사: [hetero-cut 검토](09-13/08-research-review/README.md), [MicroSFL 충실도](09-17/01-microsfl-fidelity/README.md), [live_async](10-21/06-live-async/README.md), [실제 Mininet](10-26/02-mininet-wired/README.md).

이 목록은 주제별 진입점이다. 생략된 날짜·PLAN·명세·외부README를 포함한 전수 목록은 [전체 목록](11-30/01-project-memory/DOCUMENT_CATALOG.md)에 있다. 11/15이전 원시 삭제로 남은 역사 링크 일부는 열리지 않으며, 현재 문서가 그 원시의 재현을 보증하지 않는다.
