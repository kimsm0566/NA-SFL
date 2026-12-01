# Gradient Estimation Implementation Plan

> 2026-11-30 문서 정리. 역사적 구현 계획: 이 파일은 작성 당시의 계획이며 현재 실행·위임 지시가 아니다. 현재 범위는 [연구 기억](../../11-30/01-project-memory/README.md)을 확인한다.


> For agentic workers: use executing-plans for inline integration, with independent IID/math/server tasks and final review.

**Goal:** 원래v6의W2/FCFS를 보존한 Prototype×SD Gradient Estimation 비교와 진단을 실행한다.

**Architecture:** 동결180 source 사본에 opt-in config/hooks를 추가한다. 별도 server는 독립 SD/Proto leaves를 한 loss/Adam으로 처리하고, 별도 Client는 upload 뒤 donor cache와 응답 뒤 full-gradient VJP를 수행한다.

**Tech Stack:** 기존 PyTorch/CUDA/Mininet TCP, pytest, Matplotlib. 모든 Python은 hsfl-keepalive 내부.

**Spec:** README.md와 2026-11-08 사용자 메시지의10개 절.

## Global Constraints

- Canonical/과거결과/원래v7 보존. 비율 최적화 수정·실험은 보류.
- GPU1 IID원래v6는GPU0 새Non-IID비교와독립. 매시작직전 busy면 실행/대기하지않음.
- 새실험은2R진단후각fresh20R,100R없음. 원래2graph/한Adam·단일Server/Job한Step·FP32공통BN.
- m/B는SD CE경로만,Proto별도·1/n·그룹1/2. 같은클래스 donor만/없으면0.

## Review Focus

- Proto가SDgradient에누출되거나.8/1/n/groupmean중복적용되지않아야한다.
- 부분batch56·m6·q1·빈donor·zero-gradient 지표가유한/명시null이어야한다.
- FastProto실제typedUL/DL와actualclassifierwork를계측하고source/data/선택indices/초기값/trace를일치시킨다.
- Donor 준비는upload뒤/응답소비앞이며originalgraph/version과두Forward장벽을보존한다.
- 진단추가VJP는단일Forward/BN2회/Adam1회를바꾸지않고phase1뒤freshA~D로시작한다.

## Tasks

- [x] 1. puretensor estimator/LOO API와RED→GREEN제어검사. detach/ties/topk/shape/zero/m/B/scaling-only검사.
- [x] 2. 별도server의packet검사와CUDA수치검사. weightedCE·독립leaves·분리합·BN/oneStep검사.
- [x] 3. 별도PipelineClient와copy config/train/runtime opt-in. 실제송신후prepare/동일graph backward·oneAdam·선택IDs 검사.
- [x] 4. 모델없는제어suite/표적CUDA검사/독립검토. rootcanonical/기존사본SHA보존; 실제 실행 전 관리 사본까지 동결.
- [ ] 5. GPU0idle확인→fresh2R진단→완료감사→freshA/B/C/D각20R. 각child시작시busy면skip/중지·대기없음.
- [ ] 6. 완료시last5/10/정확도시간/TTA/idle/큐/byte/LOO/overhead/memory와4종PNG/PDF/비교표 자동저장.

단계5 진행: 실제2R/480Jobs 분리·LOO·보존·전송정리 완료 감사 통과, 14:28 KST fresh A20R 시작. B/C/D는 선행 조건의 완료 감사와 새 idle검사 뒤에만 실행한다. 단계6의 자동 보고 구현·합성검사는 통과했고 실제 전체 보고는 모든 조건 완료 후 생성한다.

독립 IID 실험은 별도 관리자가 GPU1에서 실행하며 본 working_source와 canonical은 변경하지 않는다. Git 저장소가 없어 SHA로 확인한 독립 사본을 사용하며 Git commit을 만들지 않는다.
