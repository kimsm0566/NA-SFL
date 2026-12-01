# A2 · GPU1 적응형 baseline 비교

2026-11-25 사용자 요청으로 기존 완료 결과만 재집계했다. 새 학습/평가 없음. 최신 GPU1 `20261121_paper_adaptive_baselines_gpu1`의 HSFL/MergeSFL을 사용하며, 과거 fixed-cut 결과는 섞지 않았다.

## 첫100R

|방법|시스템 예측 방식|R100 시스템 정확도|last10|R100 전체모델 정확도|가상초|총 전송 GB|학습 visits|
|---|---|---:|---:|---:|---:|---:|---:|
|A2|Client별 Aux/Server Early-Exit|85.14|83.182|59.02|11187.07|205.869|3000000|
|HSFL|전원 full-local 전체모델|73.63|72.975|73.63|8109.79|89.469|3000000|
|MergeSFL|split 전체모델|58.36|61.179|58.36|7559.90|351.301|1321464|

총전송=학습activation+labels+gradient+모델UL/DL(십진GB). Test추론통신은학습총량에포함하지않는다. 시간은가상학습+집계/모델전송·평가/보고/제어CPU wall제외다. GPU0/1물리시간비교가아니다.

A2의 최종 EarlyExit85.14%는Client별Test ownership·Local Aux를 활용하며, baseline에는동일Aux가없다. 따라서 이 수치로같은예측구조의학습가속우세를주장하지않는다. 그림왼쪽은각방법의시스템예측, 오른쪽은A2도전체Server경로로평가한공통전체모델관점이다. 공식Test전체10000장기준이며 optimizer/학습경로차이는남는다. HSFL는이환경에서전원full-local을선택했고Merge는ID0–8만참여·방문수도작아100R가동일표본예산은아니다. baseline은미공개값을명시보완한적응형구현이며저자exact재현은아니다. 단일seed42다.

## 전체완료구간 및 TTA

A2는100R에서종료·EE85.14/전체모델59.02%. HSFL200R74.31%/16176.50초,Merge200R66.09%/15105.08초다. 그림은모든완료점까지표시하고100R표와구분한다.

시스템예측기준70%first: A2R18/4997.82초,HSFLR73/5914.98초,Merge200R내미도달.75%: A2R24/5453.25초,HSFLR139/11259.75초,Merge미도달.80%: A2R47/7189.19초,두baseline200R내미도달. 이TTA역시예측경로차이를포함한다. 우측전체모델관점에서A2는70%에100R내미도달이다.

## 산출

- [라운드 비교](../../../src/results/20261125_a2_adaptive_baselines_comparison/accuracy_vs_round.png), [가상시간 비교](../../../src/results/20261125_a2_adaptive_baselines_comparison/accuracy_vs_virtual_s.png): PNG/PDF. 왼쪽시스템예측·오른쪽전체모델이다.
- [표](../../../src/results/20261125_a2_adaptive_baselines_comparison/summary.csv), [TTA](../../../src/results/20261125_a2_adaptive_baselines_comparison/tta.csv), [검토/입력SHA/산출SHA](../../../src/results/20261125_a2_adaptive_baselines_comparison/review.json).
- [생성기](../../../src/early_exit_d/compare_baselines.py), hsfl-keepalive내CUDA_VISIBLE_DEVICES비워모델없는분석만실행. 기존결과/소스변경없음·새산출data디스크보관·덮어쓰기금지. 라운드연속성/누적시간단조성확인·기존완료감사를기반으로원시재집계했고시간그림을시각확인했다.
- 각방법기존네표준그림은A2의11/24완료문서및GPU1의11/21적응형완료문서에보존되어있다.
