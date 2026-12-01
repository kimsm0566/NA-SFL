# NA-SFL 연구 기억과 현재 상태

작성일·검토일: **2026-11-30, Asia/Seoul**. 이 문서는 기존 Markdown, 이 대화에서 명시한 연구 의도, 저장된 완료 결과를 대조한 현재 진입점이다. 관측 사실·가설·제안·승인된 실행을 구분한다. 연구자의 명시하지 않은 생각을 소급해서 만들어 넣지 않는다.

## 우리가 풀려는 문제

네트워크가 다른 Client들이 Split Federated Learning에 참여할 때 느린 Client 때문에 Global Round가 지연되고, 먼저 끝난 Client와 Server에 유휴시간이 생긴다. 통신·서버 연산·큐·Local 학습의 의존성을 바꿔 **목표 정확도까지의 시간(TTA)** 을 줄이는 것이 목적이다.

총 SD 전송량의 최소화, 서버 Gradient 제거, Auxiliary 활용, 서버 이용률 향상은 목적 자체가 아니다. 더 많은 SD를 보내더라도 라운드 시간을 늘리지 않고 수렴을 개선한다면 허용한다. 최대 큐가 한 번 커진 것보다 **라운드 중 작업이 지속해서 남는지**가 중요하다는 사용자 의도가 있었다. 최근 실험의 서버 이용률은 매우 낮아, 이를 지속적인 서버 연산 병목 환경이라고 부르면 안 된다.

## 현재 도달한 곳

| 작업 | 확인된 상태 | 핵심 결론 |
|---|---|---|
| 새 NA-SFL v2, SplitFed+A0–A4 | 각100R·총600R 완료 | 시간은 줄었지만 Full-Server TTA 개선 실패. Full SD A0부터 정확도 저하 |
| C 정체·Loss·idle 감사 | 기존 결과 분석 완료 | Gap 조건과 시간 후보 조건이 감소를 제한. 65%가 필수 학습 하한이라는 증거 없음 |
| A0 Pre/Post·Frozen/순서 진단 | **11/29 22:33:24KST 완료** | 진단1R의 FedAvg는 Server 정확도를 +3.70%p 개선. 고정 표현에서도 shuffled가 FCFS보다 좋음 |
| 이번 문서·하네스 정리 | 11/30 실행 | 원문 보존, 진입점 축약, 현재/과거/가설 구분, 전체 문서 목록과 링크 감사 |

현재 위 실험들은 모두 종료됐다. 과거 AGENTS의 PID·“진행 중” 문장은 현재 실행 지시가 아니다. 이 문서화 작업으로 새 학습·추론·재개를 승인하거나 시작하지 않는다.

## A0 진단이 새로 알려준 것

고정된 A0 R100 Global Backbone·동일30000장 SD·동일 배치·각4800 Server 업데이트에서 다음 결과를 얻었다. 기존 Server도 optimizer 상태가 없어 Adam을 reset했다.

| Server 초기 가중치 / 순서 | 최종 Full-Server | 마지막5epoch 평균 | 최고 |
|---|---:|---:|---:|
| 기존 / 섞인 packet | 63.77% | 63.148% | 75.50% |
| 기존 / FCFS packet | 51.09% | 49.828% | 54.27% |
| 새 초기값 / 섞인 packet | 58.70% | 59.516% | 65.86% |
| 새 초기값 / FCFS packet | 46.91% | 47.088% | 52.62% |

순서 효과는 기존 초기값에서 최종+12.68%p, 새 초기값에서+11.79%p다. 고정 표현에서 Server 학습 순서가 중요하다는 근거다. 하지만 Catastrophic Forgetting, Server BN running statistics, optimizer 순서 효과를 분리한 것은 아니다. 최고75.50%는 지속 정확도나 정식 TTA 성공을 뜻하지 않는다.

Pre/Post는 Local checkpoint가 없어 **R100 가중치+optimizer reset의 진단용 R101**에서 측정했다. 동일 Server로 Local Backbone 평가44.90%→FedAvg Global Backbone48.60%; Local Aux86.19%→85.57%. 이 1회에서는 집계 직후 Server 성능 붕괴가 없었다. 원래 R100의 집계 전 결과로 일반화할 수 없다.

## 읽는 순서

1. [연구 흐름과 설계 이유](RESEARCH_HISTORY.md): 왜 모델·환경·평가·구조를 바꿨는가.
2. [방법·환경·시간·평가 계약](METHODS.md): 같은 C/D/A0라는 이름이 가리키는 서로 다른 버전.
3. [실험 결과와 원시 근거](EXPERIMENTS.md): 비교 가능한 표, 결과 경로, 체크포인트 한계.
4. [가설·미해결 문제·실행 경계](OPEN_QUESTIONS.md): 현재 증거와 다음 진단을 구분한다.
5. [실행·하네스·문서 운영](OPERATIONS.md): Docker/GPU/보존/표준4그래프/파일 위치.
6. [기존 문서와 채팅의 대조](COVERAGE.md): 이미 있던 것, 업데이트한 것, 새로 기록한 것.
7. [전체 Markdown 목록](DOCUMENT_CATALOG.md): 날짜별 원본·명세·계획·외부 자료·하네스 아카이브.

## 증거의 우선순위

현재 사용자의 명시적 지시 → 해당 실험의 protocol/config와 frozen source → 완료 status·원시 지표·검토 결과 → 날짜별 보고서 → 이 통합 요약 순으로 확인한다. 과거 시작 로그보다 해당 bundle의 최종 status를 우선한다. 이름이 같아도 환경·평가·학습 경로가 다르면 수치를 합치지 않는다.

주요 원시 묶음은 `src/results/20261128_nasfl_v2_gpu0/`, `src/results/20261129_a0_diagnostics_gpu0/`다. 전자는 [v2 완료 보고](../../11-28/01-na-sfl-v2/README.md), 후자는 [A0 진단 보고](../../11-29/01-a0-diagnostics/README.md), C는 [정체 원인 감사](../../11-29/02-controller-audit/README.md)를 따른다. 11/15 이전 원시 결과 일부는 사용자 삭제 지시로 사라졌고, 과거 문서가 남아 있다고 원시가 존재하는 것은 아니다.
