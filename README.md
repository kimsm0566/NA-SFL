# NA-SFL — 네트워크 이질 SFL의 Time-to-Accuracy 연구

갱신일: **2026-11-30, Asia/Seoul**.

느린 Client의 통신 병목과 먼저 끝난 Client·Server의 유휴시간을 줄여 목표 정확도에 빨리 도달하는 방법을 연구한다. 총 SD 전송량 감소 자체가 목표는 아니다. 실제 CUDA 학습과 가상 시스템 시간을 구분해 비교한다.

**처음에는 [연구 기억과 현재 상태](docs/11-30/01-project-memory/README.md)를 읽으면 된다.** 연구의 출발점, 바뀐 설계, 실패한 가설, 최신 실험 결과와 다음 미해결 문제까지 연결되어 있다.

| 알고 싶은 것 | 문서 |
|---|---|
| 왜 지금 구조가 됐는가 | [연구 흐름·결정 이유](docs/11-30/01-project-memory/RESEARCH_HISTORY.md) |
| C/D·Aux·MKD·시간·평가 정의 | [방법과 실험 계약](docs/11-30/01-project-memory/METHODS.md) |
| 각 실험의 결과·그래프·원시 위치 | [실험 지도](docs/11-30/01-project-memory/EXPERIMENTS.md) |
| 무엇이 사실이고 무엇이 가설인가 | [미해결 문제](docs/11-30/01-project-memory/OPEN_QUESTIONS.md) |
| 작업·Docker·GPU·보존 규칙 | [AGENTS.md](AGENTS.md) · [상세 운영](docs/11-30/01-project-memory/OPERATIONS.md) |
| 전체 문서와 코드 | [문서 목차](docs/README.md) · [소스 지도](src/README.md) |

## 현재 결과

11/28 새 NA-SFL v2는 Client가 Aux를 통해 전체 batch를 독립 학습하고 Server Gradient를 반환하지 않는 구조다. Full-Server가 주 지표다. SplitFed+A0–A4 각100R는 완료됐으며, Full SD A0부터 정확도 저하가 있어 TTA 개선을 달성하지 못했다.

11/29 A0 진단도 완료됐다. 고정 Backbone에서 batch packet 순서를 섞으면 FCFS보다 최종 정확도가 약12%p 높았다. 진단1R에서는 FedAvg 뒤 Server 정확도가+3.70%p였다. 순서 효과는 확인했지만 망각·BN·표현 변동의 원인을 완전히 분리한 결과는 아니다. [최신 수치와 한계](docs/11-30/01-project-memory/README.md)를 따른다.

## 환경과 저장 위치

최근 공통 조건은 CIFAR10/ResNet18 cut2/10Client×3000장/Dirichletα=.1/B128/seed42, 독립 UL/DL 10·50·100Mbps±10%(3/4/3명), 가상 Client1.5/Server20TFLOPS다. 옛 VGG5/100명·PipeSFL 기준 환경은 별도 조건이다.

현재 서버에서는 기존 `hsfl-keepalive`를 사용한다. 코드는 `src/`, 날짜별 연구 기록은 `docs/`, 원시 결과는 `src/results/`에서 찾는다. 큰 결과는 외부 데이터 디스크에 symlink되어 있다. 문서 정리로 새 학습을 시작하거나 환경을 rebuild하지 않는다.

다른 서버 설치 자료는 [11/02 portable setup](docs/11-02/02-portable-setup/README.md), [의존성 출처](THIRD_PARTY_NOTICES.md)에 보존한다. 이 자료의 옛 모델·링크·실행 예시는 현재 연구 기본값과 구분한다.
