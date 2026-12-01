# Prototype + Random SD 10% 구현·실행 계획

> 2026-11-30 문서 정리. 역사적 구현 계획: 이 파일은 작성 당시의 계획이며 현재 실행·위임 지시가 아니다. 현재 범위는 [연구 기억](../../11-30/01-project-memory/README.md)을 확인한다.


작성일: 2026-11-04. 사용자 [명세](spec.txt)를 직접 구현·단위 검사·실제1~2round Smoke·100round 실행하는 승인된 작업이다. 기존 단일 CLI와 live_async/Mininet TCP를 확장한다. 기존 모드와 원시 결과를 보존한다.

## 설계와 인터페이스

- 새 method `na_sfl_proto_random_sd`, config `random_sd: {sample_ratio: 0.1, sample_seed: 42}`. 기본 Dual BN, Fast0.8SD/0.2Proto·Slow Hybrid도동일. q=0은 기존 Proto-only와 Slow1.0Proto를 그대로 사용한다. q∈[0,1]을 지원하지만 실행은0.1뿐이다.
- Slow 전체 forward z에서 전체 class mean p와 sampled z_sel을 같은 autograd 그래프로 보관한다. stateless SHA256(seed,round,client,batch)→독립 CPU Generator의 randperm을 사용하고 B128→13/B56→6개를 비복원 선택한다.
- 기존 packet의 `activation`/`labels`는 Hybrid에서 p/classes를 뜻한다. 추가 `counts`, `selected_sd`, `selected_labels`, `selected_indices`(int32), `sample_ratio`, `sample_seed`, `actual_batch_size`를 보낸다. 정렬한 index의 순서는 응답과 정확히 일치해야 한다.
- wire kind `HYBRID_JOB`은 prototypes/classes/counts/selected_sd/selected_labels/selected_indices와 전체 batch·ratio metadata를 실제 TCP로 전송한다. 응답 `HYBRID_GRADIENT`는 두 gradient와 classes/indices를 하나의 frame으로 보낸다. 구형 typed frame은 그대로 보존한다.
- 서버 반환 `cut_gradient`는 Hybrid에서 dict `{grad_selected_sd, grad_prototypes, selected_indices, classes}`다. Client.complete가 엄격 검증 후 `autograd.backward([z_sel,p],[g_sel,g_p])` 한 번, optimizer.step 한 번 실행한다. 단일 in-flight·동일 FCFS·Job당 Server step1회를 유지한다.
- 서버는 같은 가중치로 sd/프로토타입 domain을 각각 forward한 뒤0.8 meanCE(selected)+0.2(countweightedProtoCE+βAlign)를 한 번 backward한다. 분리된 입력leaf gradient를 step 전에 복사한다. Global Prototype은 full-batch count로만 누적하며 selected SD는 중복 누적하지 않는다.
- baseline은 완료된 `v3_bn_dual` run(마지막10round 원시평균62.453%)이다. GPU1 UUID/seed/초기값/분할/data/network hash를 검증한다. 새 classifier·Aux/Pseudo/Concat·contrastive는 없다. 원본 SD로 평가한다.

## 작업과 담당 범위

1. [x] 변경 전 활성 소스·기준선/보관 목록을 hash와 함께 동결했다. 기존50개 소스와 기준선 참조를 보존했다.
2. [x] 전송·클라이언트: RandomSDClient·sampling·typedTCP·두gradient 전달을 확장했다. 전용88개 범위 검사와 실제TCP/direct worker의 성공·실패정리를 확인했다.
3. [x] 서버·config/CLI·trainer: PrototypeServer·Dual BN·checkpoint/round validation·선택/float byte 진단을 연결했다. 수학 reference와한번update·q0동일성 검사를 통과했다.
4. [x] 지표·보고: 기준선정확도/Job+모델UL·DL/TTA 표와두정확도곡선을구현했다. 실제100round완료후자동생성하며아직성능비교결과는없다.
5. [x] 최종CPU292개·독립코드검토를마쳤다. GPU회귀suite는미실행. 실제GPU1 Mininet2round Smoke에서480jobs·Slow96Hybrid·선택1,220SD·각Client/Server480updates와두domain480forward를확인했다. Smoke자체checkpoint를검증후삭제하고기존5개를유지했다. 관리속도표검사의타이밍/horizon동일성오류를프로세스종료후고쳐기존Smoke를재검증했으며학습은반복하지않았다.
6. [x] GPU1 새 초기값100round를19:26 KST 정상완료했다. 학습중Python/YAML불변·소스57개hash를확인했다. 기준선62.453→68.633%(+6.180%p),최고71.44%/r98,최종65.80%,최초70%r75/TTA8646.863초다. 학습~평가누적11622.244초·Job UL/DL약2.52%증가이며비교표/곡선/summary·보관감사·CPU원시결과완료감사·문서를저장했다.

최종CPU292개·경고14개·CLI통과. 독립검토64개및검사수정집중검토확인. 연결setup시간·Smoke메모리peak보고를보완했다.16:11 KST GPU1 UUID고정으로fresh100round를시작했다. 원래Smoke소스/실패기록과수정후관리소스를각각보존한다. 학습소스는이후변경하지않는다.

## 운영 판단과 검토 초점

- Ruling: 현재 경로에는 유효한 Git repository가 없어 worktree/commit을 만들지 않고 기존 bind mount에서 구현한다. 변경 전 소스 snapshot/hash와 변경 목록을 보존한다. 실험 고정 경로와 기존 Docker를 유지한다.
- Ruling: 사용자가 상세 명세와 구현·Smoke·100round 실행을 직접 승인했으므로 별도의 설계 재승인을 요청하지 않는다. 새 알고리즘 선택은 하지 않는다.
- Ruling: latest 사용자 운영 규칙에 따라 CPU 반복 단위검사는 수행하되 GPU 회귀suite는 금지한다. 실제 ResNet 실행은 요청한 GPU Smoke와 본 학습으로만 검증한다.
- gradient dict가 로그에 Tensor로 유출되거나 CPU 원본 참조로 우회되지 않는지, 두 Tensor의 stream/event·pinned staging·cleanup을 모두 검사한다.
- partial B56·q0·NaN·중복/out-of-range index·라벨/count 불일치·요청/응답 순서·timeout/중복job을 검사한다.
- selected SD 정확도와 full-batch prototype 정확도를 전체 image accuracy로 혼합하지 않는다. primary는 원본 SD Test91~100round 평균이다. TTA70 미도달은null이며 단일seed/live FCFS 범위를 명시한다.
