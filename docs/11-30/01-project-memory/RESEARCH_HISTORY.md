# 연구 흐름과 결정의 이유

작성일: **2026-11-30, Asia/Seoul**. 9–10월은 기존 문서·이전 AGENTS의 역사 기록, 11월은 이 대화와 날짜별 문서를 함께 대조했다. 아래 제안은 자동 실행 지시가 아니다.

## 1. 서로 다른 cut과 파이프라인에서 출발했다

9월에는 hetero-cut Client의 activation 합류·서버 F/B·Gradient 반환·집계의 실행 흐름을 개선하려 했다. MicroSFL 원문 동작을 먼저 구현·검증하고 hetero-cut으로 확장한다는 방향이 생겼다. 작은 기능 검증을 논문 수렴 재현과 혼동하지 않는 기준을 반복 확인했다.

NaN, 매우 작은 Server 업데이트 표본 수, historical V_i 추정과 실제 label KL의 차이, 메모리 한계, forward만 반영한 시간 예측 등으로 가설과 구현을 계속 수정했다. VGG11-BN만 허용하던 모델 제한·MicroSFL 단일 실행기 지시는 당시 범위였으며 후속 ResNet/ViT/NA-SFL 승인으로 현재 범위를 설명하지 못한다. 원본은 [9월 연구 검토](../../09-13/08-research-review/README.md), [실제-label 수정](../../10-01/01-actual-label-kl/README.md), [gamma 검토](../../10-01/03-microsfl-fidelity-audit/README.md)에 있다.

## 2. 실제 비동기·장치 프로파일·네트워크를 구분했다

10월에는 ResNet18과 DeiT의 단일 GPU SFLV2, Client thread/CUDA stream·공유 Server의 live_async, Jetson/NX 참고값, 실제 Mininet 유·무선 흐름을 조사했다. 공유 A5000 실측, 가정 장치 지연, TCP 전송, 이벤트 모델 시간을 한 값으로 보고하지 않는 원칙이 생겼다. 실제 Mininet 유선5R과 무선 작은 기능 실행, 고정된 시간표 기반 분석은 서로 다른 증거다.

GPU가 여러 Client 역할을 실행한다고 실제 독립 장치 실험이 되는 것은 아니다. Profile/replay가 정확도 학습을 뜻하지도 않는다. [live_async](../../10-21/06-live-async/README.md), [Mininet 유선](../../10-26/02-mininet-wired/README.md), [Jetson 참고](../../10-19/07-virtual-jetson-results/README.md) 참조.

## 3. NA-SFL v1–v7: 느린 링크의 부담을 줄이려 했다

11월 초에는 CIFAR-stem ResNet18에서 Aux gradient, Prototype, Pseudo-SD/Residual, Random SD10%, Dual BN, Trainer–Sender Pipeline을 비교했다. 역사적 **NA-SFLv6**는 v5의 Prototype+SD10% 및 W2 gradient 누적 구조다. 뒤의 새 **NA-SFL v2(11/28)** 와는 다른 계열이다.

v7 계열에서는 추정 Gradient/표현 정렬·서버 적응을 시도했지만 학습 신호의 일치와 비용·버전·샘플량을 구분해야 했다. [초기 통합 비교](../../11-06/02-all-experiments/README.md), [v6 흐름](../../11-06/03-v6-queue/README.md), [v7 표현 검토](../../11-07/07-v7-feature-representation/README.md)에 당시 결과가 남아 있다.

## 4. VGG5·100명에서 연산 시간 모델의 문제가 드러났다

사용자는 ResNet18에서 빠르던 v6가 VGG5·다수 Client에서 SplitFed와 비슷해진 이유와, 대표 타임라인에서 한 Client가 오래 걸린 이유를 물었다. 데이터 증강은 Dataset을 읽는 매 local 방문 때 Random Crop/Flip으로 적용됐다. 전역 CPU RNG를 보호하는 공유 lock은 준비를 직렬화할 수 있다. Client별 RNG/loader 분리나 사전 증강은 가능한 설계지만, 매번 다른 augmentation을 보는 학습 의미가 달라져 임의 적용하지 않았다.

이후 질문은 최대 큐가 아니라 평균 대기 작업 수·비어 있지 않은 시간 비율, Server/Client 속도 비율로 옮겨갔다. “Server가13.3배 빠르다”는 능력 계수만으로13개 batch 동시 처리를 의미하지 않는다. 단일 FCFS 자원은 순차 서비스하며 실제 서비스 시간은 해당 구간 FLOPs에 의존한다.

20TFLOPS의 FLOPs/FLOPS 계산 목표는 B128에서 약0.1ms였지만, A5000 실행 경로는 평균6.334ms(SplitFed),10.252ms(v6 full SD)였다. 작은 kernel·launch·검사·동기화·메모리·추정 FLOPs 범위 차이 때문에 명목 목표와 wall이 일치하지 않았다. 이를 A5000의 물리 peak TFLOPS로 해석하지 않는다.

공통8192배로 실제 지연을 늘려 비율을 맞추는 보정은 통신/연산 상대비와 실제 라운드를 크게 바꿨다. 긴 라운드·strict 시간 오차 실패를 거쳐 사용자는 A5000 실측 속도 모사를 중지했다. 후속 결론은 **실제 CUDA로 학습하되 시스템 시간은 별도 가상 이벤트 시계**로 계산하는 것이다. 현재8192배/sleep 보정을 재사용하지 않는다. [계측](../../11-14/04-a5000-server-timing/README.md), [가상 시계 구현](../../11-14/05-virtual-time-learning/README.md) 참조.

## 5. 네트워크 이질성과 서버 큐 환경을 분리했다

처음 HASFL/AdaptSFL 참고 링크보다 느린 Client UL 차이가 작다는 지적이 있었다. 기존 VGG5/100명 환경을 network_heterogeneity라 명명하고 일반/저속 UL·DL 범위를 분리했다. PipeSFL의 큐 문제를 보려면 명목 대역폭만 맞출지, 모델·규모·지연 그룹도 맞출지 논의했고 사용자는 후자를 선택했다.

PipeSFL 기준은 ResNet50/CIFAR100/기본64명/230Mbps 및4:3:2:1지연 그룹이다. 절대 CPU lag를 확인하지 못해 Server20/기준Client1.5TFLOPS의 가상 기준을 쓰기로 했다. 이는 논문 물리 하드웨어 절대초 재현이 아니다. Server5TFLOPS·네트워크 이질성을 결합하는 아이디어도 나왔지만, 이를 이후 모든 실험의 승인된 기본값으로 바꾸지 않았다.

현재 Aux 실험은 별도 ResNet18/10명/10·50·100Mbps(3/4/3명)·±10% 독립UL/DL 환경이다. 과거100명 링크와 혼용하지 않는다. [환경 명명](../../11-14/13-pipesfl-environment/README.md), [현재 링크](../../11-18/02-adaptive-sd-network/README.md) 참조.

## 6. Auxiliary로 어려운 SD를 예측하고 선택했다

Phase1은 Auxiliary의 CE/entropy가 Server 난이도를 예측하는지, Phase2는 실제 선택 전송이 성능을 보존하는지, Phase2.5는 entropy 선택의 효과와 class/selection bias를 확인했다. Top entropy만 보내면 편향될 수 있어 Random을 섞었고, Mix50 추가seed도 사용자 요청으로 수행했다. Mix80은 사전 last10 기준의 잠정 선택이지 보편적 우승 정책이 아니다.

기존 구조에서 Aux는 detached SD로 학습했으며 Backbone은 선택 SD의 Server Gradient로 학습했다. 미전송 샘플이 Aux를 학습시키더라도 Backbone CE 경로까지 이어지는 것은 아니었다. [Phase1](../../11-15/02-phase1-aux-difficulty/README.md), [Phase2](../../11-15/03-phase2-selective-sd/README.md), [Phase2.5](../../11-16/01-phase25-mix50-seeds/README.md) 참조.

## 7. C와 D 예산을 결합하다가 목적을 다시 정리했다

Adaptive SD에서 C는 빠르게 끝난 Client 기준 시간에 맞추는 multiplicative 전송 계수, D는 불확실한 샘플 비율에 따른 학습 예산이었다. 처음 C×D를 쓰자 두 감소가 겹쳤고, 사용자는 MAX(C,D) 비교를 요청했다. D0–D3와 Otsu를 비교하고100R로 늘렸으며, 느린 Client의 잔여 straggler를 보려고 Cap15/10도 비교했다.

“느린 Client가 더 줄일 수 없다면 중간·빠른 Client를 더 학습시켜 시간을 맞추자”, “줄였다 다시 늘리기보다 천천히 줄이자”는 의도가 현재 Slack의 배경이다. 최소 통신량이 목표가 아니라 시간 안에서 유용한 Server 학습을 늘리는 것이 목표다. [Adaptive](../../11-18/01-adaptive-sd-v1/README.md), [MAX](../../11-20/03-max-sd-budget/README.md), [Cap](../../11-21/04-budget-straggler-mitigation/README.md) 참조.

## 8. 평가를 Early-Exit으로 바꾸고, 다시 Server를 주 지표로 정했다

Client별 Aux가 실제 추론에 쓰인다면 전체 Test를 Server로만 평가하는 것은 시스템 동작을 놓친다는 사용자 지적이 있었다. 실제 train class 비율을 반영한 고정 Client Test ownership·Global Backbone+Local Aux·micro 집계·Hnorm .5 분기로 EE를 primary로 바꿨다.

NewD에서 +.2와 D하한을 제거하고 Top100을 비교했다. EE는 좋아 보였지만 후반 offload가2~3%로 줄어 대부분 Aux가 처리했다. 사용자는 Server가 충분히 학습되지 않는 문제를 제기했다. Low-H 정확도와 Aux/Server 공동정오답을 저장해 서버의 교정과 손실을 직접 셌다.

MLP128은 Residual Aux보다 연산비용이 작아 기본 후보가 됐다. 추론 threshold를.05로 낮추기만 하면 서버 순손실이 커졌다. Training threshold도.05로 낮춰 학습량을 늘렸지만 비용이 크게 늘고 낮은 추론threshold의 EE도 개선되지 않았다. “threshold 불일치가 유일한 원인”은 입증되지 않았다. [평가 변경](../../11-24/01-early-exit-new-d/README.md), [paired 분석](../../11-25/02-aux-server-diagnostic/README.md), [train.05](../../11-26/02-mlp128-training-threshold/README.md) 참조.

## 9. 11/28 새 v2: Server Gradient 없이 Client 독립 학습

새 명세는 Aux 입력 detach를 제거해 전체 Local CE로 Backbone을 학습하고, Server는 선택 SD만 처리하며 Gradient를 반환하지 않도록 바꿨다. Client가 응답을 기다리지 않고, 현재 Aux→Server와 직전 round Server→Aux의 정답Teacher MKD로 간접 정렬한다. C를 Knowledge Deficit+최소 예산+Global FCFS Slack으로, D를 Monitoring→Hard→RandomEasy로 재정의했다. 최종 추론에는 Aux를 사용하지 않으므로 **Full-Server를 primary로 복귀**시켰다.

A0–A4로 ablation을 나눴기 때문에 Full SD A0부터 성능이 낮다는 것을 확인했다. C/D/MKD만 탓할 수 없고, 통신량이 줄었다는 이유로 성공이라 할 수 없었다. [새 v2](../../11-28/01-na-sfl-v2/README.md) 참조.

## 10. 현재: 알고리즘 튜닝보다 A0 원인 진단

가설은 Client별 Feature Space 차이, FedAvg 전후 불일치, FCFS와 Non-IID의 간섭/망각이다. Local88%는 Client 분포에 맞춘 개인화 Aux의 성능이어서 공유 Server 성능과 같은 조건이 아니다. C/D를 유지한 채 Pre/Post와 Frozen+순서를 먼저 보자는 순서가 승인됐다. Auxiliary FedAvg와 일부 Batch만 Server Gradient를 반환하는 Hybrid는 후속 아이디어일 뿐 실행하지 않았다.

완료 진단은 섞인 순서의 이점을 보였고, 진단1R에서는 FedAvg가 오히려 Server 정확도를 높였다. 따라서 “FedAvg 순간의 붕괴가 주원인”이라고 단정할 수 없다. 고정 표현에서도 수렴 변동이 있어 BN·순서·추가 학습량을 더 분리해야 한다. [현재 가설표](OPEN_QUESTIONS.md)와 [완료 진단](../../11-29/01-a0-diagnostics/README.md)을 따른다.
