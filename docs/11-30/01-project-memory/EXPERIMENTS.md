# 실험 결과와 근거 지도

작성일: **2026-11-30, Asia/Seoul**. 환경·주 지표가 다르면 직접 순위를 합치지 않는다. 단일 seed, 물리GPU 차이, 실패·부분종료를 구분한다.

## 새 NA-SFL v2 · seed42 · GPU0 · 각100R

| 방법 | 최종 FullServer % | last10 % | 최고 % | 누적 가상초 | SD GB |
|---|---:|---:|---:|---:|---:|
| SplitFed | 65.28 | 63.473 | 70.26 | 66233.68 | 393.216 |
| A0 Decoupled Full | 46.06 | 53.864 | 61.81 | 33769.03 | 393.216 |
| A1 Full+MKD | 44.01 | 52.973 | 60.59 | 33778.39 | 393.216 |
| A2 C+Random | 43.36 | 53.399 | 62.31 | 28768.89 | 373.728 |
| A3 C+D | 44.04 | 52.465 | 59.95 | 28879.02 | 374.102 |
| A4 C+D+MKD | 41.32 | 50.606 | 59.44 | 28686.32 | 373.363 |

600R/1800만visits/600만Test,6audit/checkpoint replay PASS. A4 시간−56.69%지만last10−12.867%p다. 60% first TTA는Split19271.81/A022226.39/A126712.19/A222967.77초,A3/A4미도달. 60%Stable3는Split만35083.92초. 70%first도Split만60232.83초,75/80%는전부미도달이다. 낮은목표50%의일부개선을높은목표의성공으로바꾸어말하지않는다.

[비교CSV](../../../src/results/20261128_nasfl_v2_gpu0/main/comparison/summary.csv) · [TTA](../../../src/results/20261128_nasfl_v2_gpu0/main/comparison/tta.csv) · [라운드 그래프](../../../src/results/20261128_nasfl_v2_gpu0/main/comparison/accuracy_vs_round.png) · [시간 그래프](../../../src/results/20261128_nasfl_v2_gpu0/main/comparison/accuracy_vs_time.png) · [완료 보고](../../11-28/01-na-sfl-v2/README.md).

## A0 진단: Feature 고정·순서 분리

진단1R Pre→Post FedAvg: Server44.90→48.60%(+3.70%p),Aux86.19→85.57%. 원래R100의재현이아니라R101진단/optimizer reset/R100trace재사용이다.

| Server 초기값 / packet 순서 | epoch0 % | 최종20epoch % | last5 % | 최고 %(epoch) |
|---|---:|---:|---:|---:|
| existing / shuffled | 46.06 | 63.77 | 63.148 | 75.50(7) |
| existing / FCFS | 46.06 | 51.09 | 49.828 | 54.27(2) |
| fresh / shuffled | 10.95 | 58.70 | 59.516 | 65.86(13) |
| fresh / FCFS | 10.95 | 46.91 | 47.088 | 52.62(11) |

동일SD30000장/240packet/각4800updates,4조건80epoch. 기존Server도Adamreset. Shuffle은sample을섞은것이아니라batch packet순서만바꿨다. FrozenBackbone은eval/BN고정이지만ServerBN은정상학습되어,순서효과의원인을가중치망각만으로한정할수없다. 최고값은Test의사후관측이며모델선택기준으로쓰지않았다.

[상세](../../11-29/01-a0-diagnostics/README.md) · [원 비교](../../../src/results/20261129_a0_diagnostics_gpu0/summary.csv) · [그래프](../../../src/results/20261129_a0_diagnostics_gpu0/frozen_accuracy_updates.png) · [11/30 재검토](../../../src/results/20261129_a0_diagnostics_gpu0/result_review_20261130/review.json). 추가GPU실행없이84metric행·80개순서·source190py·원checkpointSHA를확인했다.

## C 정체·D 구성·idle

C감소/유지/복구는A2=73/920/7,A3=66/924/10,A4=68/921/11. 810건씩은warmup/관측기간대기여서실제window판단은190건씩이다. A4실제유지111은Gap55/ServerCE6/시간이득없음28/다른후보선택22. 복구11전부Gap>5%,10건은CE악화<=5%다. 65%의학습상필수하한은미입증이다.

A4R100slow minimum65%+Slack3%p=final68%,medium/fast100%. 마지막20Rslow실전송72.667%,serverutil약.868%. 중간/빠른Client는100R내내100%전송하면서도후반idle182.37/213.95초다. Slack은100%이상의고유SD를만들지않는다. D는후반Hard가적어RandomEasy로예산을채운다.

[C감사](../../11-29/02-controller-audit/README.md) · [C그래프](../../../src/results/20261128_nasfl_v2_gpu0/budget_rates_20261129/C_transmission_rates.png) · [D그래프](../../../src/results/20261128_nasfl_v2_gpu0/budget_rates_20261129/D_selection_rates.png).

## 이전 EE·Threshold·경량Aux 계열

| 실험 | 관측 결과 | 판단과 한계 |
|---|---|---|
| NewD A0/A1/A2각100R | last10EE82.914/82.030/83.182%,가상17701/11190/11187초 | A2시간−36.80%. FullServer last10은69.772/61.908/62.990%로저하. EE만으로Server성공판정불가 |
| Residual/MLP128/Linear각100R | last10EE83.182/85.482/80.415% | MLP Aux FLOPs−94.36%,80%StableTTA−20.31%대Residual. 총시간−.96%,GPU0/1차이 |
| MLP train.5,eval.5→.05 | EE85.14→76.02%,offload2.40→51.75% | 추론에서Server를더쓰는것만으로개선안됨 |
| MLP train.05,eval.05 | EE74.27%,FullServer68.41% | 이전Full64.81보다높지만가상시간5.010배/SD3.101배,낮은threshold의EE는개선없음 |
| 같은sample joint분석 | A2LowH Aux8437/9793=86.153%,routed207에서Server순기여−5정답 | Server교정수와새오답수를함께세야함 |

출처: [NewD](../../11-24/01-early-exit-new-d/README.md),[경량Aux](../../11-25/03-lightweight-aux-gpu1/README.md),[joint](../../11-25/02-aux-server-diagnostic/README.md),[추론threshold](../../11-26/01-mlp128-inference-threshold/README.md),[학습threshold](../../11-26/02-mlp128-training-threshold/README.md). 이계열은ServerGradient있음·Auxdetach로새v2와다르다.

## 이전 비교를 읽는 표지

| 계열 | 기존 보고에 있는 결론 | 근거 |
|---|---|---|
| Phase1 | Aux난도/Server난도의상관·HardRecall확인,소수class과신/단일seed한계 | [Phase1](../../11-15/02-phase1-aux-difficulty/README.md) |
| Phase2/2.5/Mix50추가 | Entropy가Random보다좋은3seed경향,Mix80잠정선택,Mix50보편우세아님 | [3seed](../../11-16/01-phase25-mix50-seeds/README.md) |
| PhaseD D0–D3×3seed×20R | last10평균41.096/41.368/42.255/38.845%,D2소폭정확도개선·비용증가,D3후반저하 | [PhaseD](../../11-19/01-phase-d-budget/README.md) |
| MAX100R | D0/D1/D2/D3 last10=65.334/69.772/64.608/61.522%. 전용문서일부부재·이전AGENTS기록 | [원문보존](../02-documentation-cleanup/archive/AGENTS.before-cleanup.md) |
| Full/C/D1/MAX/Cap15/Cap10 | last10=70.001/59.912/66.064/69.772/64.447/66.085%,Cap10시간단축과정확도저하 | [Cap](../../11-21/04-budget-straggler-mitigation/README.md) |
| Merge/HSFL공통200R고정제어 | 최종72.06/74.31%,HSFL70%TTA빠름·전구간우세아님 | [고정](../../11-21/02-native-baselines-alpha01/README.md) |
| Merge/HSFL적응200R | 최종66.09/74.31%,Merge9명·visits43.97%,HSFL전원full-local/SD0 | [적응](../../11-21/03-paper-adaptive-baselines/README.md) |
| 공개코드원조건 | HSFLDir.5는129/300R에서watchdog오판종료,최종81.99%,300R완료아님 | [부분결과](../../11-20/02-code-first-paper-runs/README.md) |
| VGG5 virtual Split/v6 | 255/393R,최고77.75/77.39%,평균가상round1.0797/.9791초,지속큐혼잡아님 | [비교](../../11-14/08-virtual-vgg5-comparison/README.md) |
| PipeSFL64명GPU1/Fed5hGPU0 | Pipe39/50R부분종료,Fed838관측. 다른모델·시계·종료조건 | [종료보고](../../11-15/01-gpu-results/README.md) |

## 원본의 존재·재현성

삭제된11/15이전원본을문서정리를위해복원하지않는다. 성공source snapshot과실패attempt/recovery를섞지않는다. inference-only checkpoint로optimizer/RNG/Localprestate를복원할수있다고주장하지않는다. 매Rlogits가있으면threshold재집계는가능하지만매R모델이없으면임의새모델평가를복원할수없다.

전체자료의위치는[Markdown전체목록](DOCUMENT_CATALOG.md)에있다. 증거가문서기록뿐인항목과새원시재감사를통과한항목을구분해서읽는다.
