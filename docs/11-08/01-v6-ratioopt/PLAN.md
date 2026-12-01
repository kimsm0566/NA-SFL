# NA-SFLv6-RatioOpt Implementation Plan

> 2026-11-30 문서 정리. 역사적 구현 계획: 이 파일은 작성 당시의 계획이며 현재 실행·위임 지시가 아니다. 현재 범위는 [연구 기억](../../11-30/01-project-memory/README.md)을 확인한다.


작성일: 2026-11-08. Spec: [설계](README.md). 모든 실행 Docker hsfl-keepalive, 모델CUDA전용, GPU회귀suite금지, 기존source/raw/checkpoint보존.

- [ ] Task1: source175격리복사/hash, 신규control/시나리오측정중심/meanQueue tie/CE옵션/실패fallback의제어tests를RED→GREEN. 무결성오류는fatal로구분.
- [ ] Task2: ratio_runtime opt-in연결과A/B/C/D configs. nativeLoop/정수count/GlobalProto/BN/step계약 유지. 표적CUDA검사1개만재실행.
- [ ] Task3: 공통4plot모듈과synthetic queue/선택 tests, representative/maxsnapshot의실데이터geometry를검증. canonical분석/실행기hook과AGENTS/srcREADME에항상4종정책 반영. 기존바이트보존사본과의도적canonical변경map기록.
- [ ] Task4: 독립검토/소스·관리자freeze/실제GPU0 C,D,B,A각5R. 실데이터5R/steps/選択/bytes/q동일성/fallback/네트워크정리/자체모델폐기감사. 100R시작없음.
- [ ] Task5: four-standardplots+명세8지표의비교진단,예측vs실측/전송/coverage/queue/idle/정확도/TTA CSVJSONPNG/PDF·재현명령·기존원본hash검증보고.

병렬작업: GPU1FedOptima IID2h는별도담당자가독립source에서원본수식/학습구조를유지하고partition/time종료/관측계측만변경한다. 공통plot모듈전달후freeze하며두GPU소스를서로수정하지않는다.
