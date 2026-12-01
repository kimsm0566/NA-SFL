# Phase 2.5 실행 전 확정 — 2026-11-15

사용자 첨부 `user_spec.md`의 두 단계와 20R를 그대로 따른다. 기존 Phase2 A/B/C seed42를 재사용하고 새 E/F 두 실행 뒤, 43/44의 A/B/C/선정Mix 각 네 실행을 한다. LocalCE 재학습은 없다. 물리 GPU0 A5000 한 개에서 순차 실행하며 GPU1은 사용하지 않는다.

선정 기준은 **last10 Test 평균 내림차순 → 최종 Test 내림차순 → R2–20 ClientRound TV 평균 오름차순 → 완전 동률이면 mix80**로 미리 고정한다. 후속 Phase3 기본 정책도 동일 예산의 Random/Entropy/선정Mix 중 3seed last10 평균, 최종 평균, TV 평균 순서로 정한다. 3seed·20R의 경험적 잠정 선택이며 유의성·인과를 주장하지 않는다. seed42의 정책 선정 낙관성을 명시하고 독립 43/44 효과도 별도 보고한다.

전체 부분 예산은 ceil(.2B), Entropy 정수 수는 `(percent*m+50)//100`인 half-up 반올림이다. B128은 E21+5/F13+13, B56은 E10+2/F6+6이다. Entropy 동률은 원래 배치 인덱스, 최종 전송도 원래 순서다. Random은 Entropy 선택을 뺀 후보에서 중복 없이 뽑는다. 기존 Random 정책의 seed42 난수 스트림은 바이트 동일하다. Mix는 `phase25_mix80`/`phase25_mix50` 이름공간의 독립 SHA 기반 NumPy Generator를 쓴다.

새 seed는 분할·기본 모델 초기화·배치 순서·증강·Aux 초기화·선택 난수 모두에 적용한다. 동일 seed의 초기 모델/Aux/분할/원본 batch/증강 SHA가 정책 간 같은지 감사한다. 실제 live FCFS 서비스 순서는 따로 기록하며 재현 결정성을 주장하지 않는다. 모든 정책의 R1 full warmup도 서비스 순서 차이로 최종 모델·Test가 달라질 수 있다.

나머지 Phase2 학습 동작은 유지한다. 10×3000/B128/last56, ResNet18 CIFAR stem/cut2, α.1 capacity-balanced, 기존 Adam/FedAvg/reset, Client별 독립 persistent Residual B/Adam, 전체 배치 detach Aux CE, 선택 SD mean Server CE와 무배율 cut gradient만 Client에 적용한다. Network/Compute simulation, LocalLoss, Proto, 추정gradient, 비율최적화, checkpoint는 사용하지 않는다.

TV/선택 편향 통계는 full warmup을 제외한 R2–20이다. 희소 클래스는 **Client 내 0<빈도<5%**, 다수는 **빈도≥20%**, 중간 5~20%를 별도로 기록한다. 클래스는 해당 Client에 존재하는 경우만 coverage 분모에 넣는다. 방문 수 가중 retention과 ClientRound TV 단순 평균을 구분한다. seed 간 표준편차는 ddof1이다. 추가 seed에 실행하지 않은 탈락 Mix는 n1/표준편차 미측정으로 표시한다.

원본 Phase1/2 소스·원시·그림·상태와 이전 legacy 모델/registry 보호 SHA를 검증 전·후 확인한다. 모든 코드 실행은 기존 hsfl-keepalive와 /workspace/HSFL/src에서 수행한다. GPU 입장 기준 UUID/no-process/0% utilization/free≥80%를 유지하며 raw query를 남긴다. 프로세스 없이 utilization만 남은 경우 1초 간격 최대2회만 재조회한다. 점유나 메모리 부족은 즉시 차단한다.
