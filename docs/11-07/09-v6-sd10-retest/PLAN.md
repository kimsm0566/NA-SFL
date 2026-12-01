# 원래 v6·SD10% 재실험 계획

> 2026-11-30 문서 정리. 역사적 구현 계획: 이 파일은 작성 당시의 계획이며 현재 실행·위임 지시가 아니다. 현재 범위는 [연구 기억](../../11-30/01-project-memory/README.md)을 확인한다.


사용자 지시: GPU0의 SD100% 변형 대신 원래 v6의 SD10%+Prototype과 동일 파이프라인의 SD10%-only 두 조건을 새 FLOPs/FLOPS·변동 링크에서 각100round 재실험한다. Fast8명 전체SD, Slow0·5만 random10%(B128→13/B56→6)다. 기존 PiPAR 완료 후 GPU0에서 순차 실행하며 진행 중 canonical166개와 기존 결과를 덮어쓰지 않는다.

- v6 Proto+SD10: 원래 `na_sfl_trainer_sender_pipeline`, W2accum2, DualBN, Fast/Slow .8SD+.2(ProtoCE+.1MSE), GlobalProto round1회, Proto/SD 두 gradient를 같은Client그래프에 연결. 원래의 `slow_proto_weight=1`은 q0 전용이며 이번 q.1은 .8/.2 Hybrid 경로다.
- v6 SD10-only: 같은 W2accum2, Fast fullSD/Slow selectedSD, CE1.0, Proto/Aux/MSE없음. 기존 사용자 SD-only 계수1.0 선택을 유지한다. 과거 W1 SD-only(v5.5)와 구분한다.
- 둘 다 Client10×3000/α.1/B128/Adam.001·wd.0005/seed42/동일초기값·분할·rate표·Client1~2TFLOPS/Server20TFLOPS/±10%실제Mininet. ClientfullbatchForward/FedAvg방문수·평가fullSD유지.

## 구현·검증

- [x] canonical166 SHA 확인 후 `src/results/20261107_v6_sd10_retest_gpu0/launch_source/`에 분리 복사. results는 공용대장/최종5개정책으로 연결.
- [x] Model없는 RED: 두 config 허용/Slow-only sampling contract/typed SD13·6 전송/Server SD+Proto FLOPs 합과oneAdam/queue 선행완료·idle guard.
- [x] 분리사본 config/pipeline/actor/protocol/roundguard/compute만 변경. 원래 PrototypeServer loss/gradient/집계 bytes보존. Q1config/과거원시결과보존.
- [x] GREEN 모델없는 제어·전송·집계48개/큐5개 및 독립 read-only 검토.
- [ ] GPU0 idle 후 선택gradient VJP/groupmean/oneAdam CUDA수치검증(단일표적검사, 회귀suite아님).
- [x] 완료된 PiPAR 및 supervisor종료/GPU0idle/원래166SHA/네트워크closed를 확인하는 지연실행기 등록. 17:35 KST PID453536, waiting_for_pipar.
- [ ] 두 조건의 실제2roundSmoke를 모두 감사한 뒤 fresh100round씩순차실행. Smoke자체모델검증폐기·기존대장보존.
- [ ] 각100round완료 후 원시/artifact/source·원래초기값/분할/속도표·240Server/120ClientStep/round·Slow610selectedSD/round/정확도/시간/idle/통신을 재검증하고 동일환경SplitFed·SD100과비교표·PNG/PDF자동생성.

## 경계

완료round의 Client sample coverage와 FedAvg weights는항상3000/명이다. SD-only wire의 actual_batch_size는전송된13/6개이고 Hybrid actual_batch_size는Proto count용full128/56이다. Slow selected tensor는원래 retainedForward 그래프의slice이며 gradient를1/2로누적해한번Step한다. B/m 보정없음. Client FLOPs는fullbatch F/B기준, Server FLOPs는실제SD/Proto forward표본수합과한Adam이다. Proto평균/표본선택/통신은기존profile제외항목이며actualwall하한·overrun기록을유지한다.

새 queue시작은GPU실행/100R완료가아니다. 실패시후속조건중단, 기존모델/로그보존, GPU1미사용/100R추가자동확장없음.
