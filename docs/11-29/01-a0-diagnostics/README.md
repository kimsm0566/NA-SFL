# A0 표현·집계·서버 순서 진단

작성일: 2026-11-29. **2026-11-30 완료 결과 검토:** 11/29 22:33:24KST 종료·status.completed/completion_review PASS. 아래 실행 순서는 과거 계획이다. 추가 학습·추론·재개 없이 CPU로84metric행·80epoch순서·source190py/원checkpointSHA·동일초기Server 쌍·고정30000ID를 재검토했다.

| 조건 | 초기 FullServer % | 최종 % | 마지막5epoch 평균 % | 최고 %(epoch) |
|---|---:|---:|---:|---:|
| existing + shuffled | 46.06 | 63.77 | 63.148 | 75.50(7) |
| existing + FCFS | 46.06 | 51.09 | 49.828 | 54.27(2) |
| fresh + shuffled | 10.95 | 58.70 | 59.516 | 65.86(13) |
| fresh + FCFS | 10.95 | 46.91 | 47.088 | 52.62(11) |

조건마다20epoch/4800updates/600000visits이며기존Server도optimizer reset이다. 동일Feature·배치에서순서만바꿔최종+12.68/+11.79%p차이를확인했다. ServerBN은일반학습모드라가중치망각과BN/optimizer순서효과를분리하지못했다. 최고75.50%는지속정확도/TTA성공이아니다.

진단용R101에서동일Server로PreFedAvg LocalBackbone44.90%→PostFedAvg GlobalBackbone48.60%(+3.70%p),Aux86.19→85.57%다. 이1R에서는FedAvg직후Server성능저하가없었다. R100Local/optimizer가없어reset한진단이므로원래R100/전체round의집계효과로일반화하지않는다.

[요약CSV](../../../src/results/20261129_a0_diagnostics_gpu0/summary.csv) · [업데이트별정확도](../../../src/results/20261129_a0_diagnostics_gpu0/frozen_accuracy_updates.png) · [Pre/Post비교](../../../src/results/20261129_a0_diagnostics_gpu0/pre_post/comparison.json) · [재검토](../../../src/results/20261129_a0_diagnostics_gpu0/result_review_20261130/review.json) · [현재가설](../../11-30/01-project-memory/OPEN_QUESTIONS.md).

사용자 2026-11-29 실행 지시에 따라 GPU0에서 별도 `20261129_a0_diagnostics_gpu0`를 실행한다. 기존 v2 source/input/결과 및 C·D는 변경하지 않는다. Auxiliary FedAvg 및 새로운 알고리즘은 이번 범위에 포함하지 않는다.

## Pre/Post FedAvg

A0 R100 inference checkpoint에는 Global Backbone/Server/10개 Aux만 있고 Local Backbone·optimizer가 없다. 원래 R100의 집계 전 상태는 복원 불가하다. 대신 R100 가중치에서 모든 optimizer를 새로 시작하는 **진단용 R101 한 라운드**를 수행한다. 동일 partition/증강 생성기/Full SD/비차단 FCFS 구조·R100 링크 trace 재사용으로 240개 packet을 처리한다. 집계 직전 Local Backbone 10개를 보존하고 동일 Server·동일 Client Test ownership에서 평가한 뒤 FedAvg하고 재평가한다. 원래 R100에서의 집계 손실 또는 optimizer를 유지한 정상 resume 결과라고 해석하지 않는다.

## Frozen Backbone × 순서 × 초기 Server

A0 R100 Global Backbone을 eval 모드로 고정해 BN 통계도 갱신하지 않는다. 원래 Client partition의 30000장에 R100 증강/배치 생성기를 한 번 적용하고 FP32 SD 240packet을 고정 보존한다. 모든 조건에서 완전히 동일한 SD/labels/배치 크기를 사용한다. Test 10000장도 동일 Global Backbone·원래 정규화로 평가한다.

4조건: 기존 R100 Server 가중치 / 원래 초기 Server 가중치 각각에 대해 shuffled packet 순서 / 원래 R100 FCFS packet 순서를 적용한다. Shuffle은 batch packet 순서만 매 epoch 바꾸고 샘플을 재배치하거나 class-balanced sampling하지 않는다. FCFS는 고정 pool의 순서 효과를 분리하기 위해 R100 순서를 반복하며 매 epoch 네트워크를 재시뮬레이션하지 않는다. 기존 Server 조건도 optimizer checkpoint가 없어 Adam 상태를 reset하며 모든 조건에 동일 optimizer/LR/WD를 적용한다.

각20epoch·epoch당240업데이트/30000장·조건당4800업데이트/600000visits, 전체80epoch다. CE만 사용하고 Aux/KD/C/D는 갱신하지 않는다. 중간 Test 성능으로 종료·LR·조건을 바꾸지 않는다. Test 평가 비용은 학습과 구분하며 이번 고정 feature 진단을 end-to-end TTA 실험으로 보고하지 않는다. 추가 학습량 효과와 moving feature 효과가 완전히 분리되는 실험은 아니라는 한계를 유지한다. 자동 추가 epoch/seed/재시도/resume 없음.

## 검증과 산출

원 A0 checkpoint 평가 logits/entropy exact 재현 → 진단1R Pre/Post → 고정 SD 생성 → server-only update/Backbone hash 보존 smoke → 4조건 순차 실행이다. 실행 전 GPU0 idle/UUID 확인, source SHA 및 원 checkpoint SHA 동결. 각 epoch Backbone hash 불변/30000visits/유한 loss 검사. 원래 result는 읽기 전용으로 사용한다.

소스: `src/diagnostic_a0_20261129.py`를 기존 v2 동결 source218개와 함께 새 bundle/source에 복사한다. 실행 cwd=새 source, CUDA_VISIBLE_DEVICES=GPU0 UUID, `python -u diagnostic_a0_20261129.py`. 상태는 새 bundle/status.json, 실행 로그는 run.log다. 산출은 checkpoint_review.json·smoke_review.json·pre_post/·fixed_packets/·고정 packet manifest·조건별 epoch순서/최종checkpoint·metrics.csv·summary.csv·frozen_accuracy_updates.png/pdf다.
