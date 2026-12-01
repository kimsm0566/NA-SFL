# Cap10 · GPU1 적응형 HSFL/MergeSFL 비교

2026-11-22 사용자 요청에 따라 완료된 원시 결과만 재집계했다. 새 학습·평가·재개는 없다. 이전 고정 제어 GPU1 결과가 아니라 `20261121_paper_adaptive_baselines_gpu1`의 최신 적응형 결과를 사용한다.

## 첫 100라운드

|방법|R100 정확도|최고|마지막10 평균|누적 가상초|방문 표본|총 전송 GB|
|---|---:|---:|---:|---:|---:|---:|
|Cap10|67.61|73.75|66.085|9543.21|3000000|249.246|
|HSFL|73.63|74.22|72.975|8109.79|3000000|89.469|
|MergeSFL|58.36|63.12|61.179|7559.90|1321464|351.301|

## 전체 완료 구간

|방법|라운드|최종|최고|마지막10 평균|누적 가상초|
|---|---:|---:|---:|---:|---:|
|Cap10|100|67.61|73.75|66.085|9543.21|
|HSFL|200|74.31|75.16|74.300|16176.50|
|MergeSFL|200|66.09|66.93|66.015|15105.08|

공통 모델/데이터/seed42/Dirichlet.1/링크 생성 조건이다. 첫100R 비교도 동일 표본 예산 실험은 아니다. Merge는 배치·참여를 조절하여 방문 수가 다르며, 이번 실행 내내 ID0–8만 참여했다. HSFL은 전원 full-local/B128을 선택해 SD/반환 gradient는 0이고 전체 모델을 교환했다. Cap10과 두 baseline은 optimizer와 학습 경로도 다르다. 단일 seed 결과이며 논문의 미공개 설정을 명시 보완한 구현으로 저자 exact 재현은 아니다.

시간은 FLOPs/FLOPS 기반 가상 학습+집계/모델 교환으로 평가·보고 및 제어기 CPU wall을 제외한다. 물리 GPU0/1의 wall 속도 비교가 아니다. 총 전송량은 SD activation+int64 labels+반환 gradient+모델 upload/broadcast의 십진 GB다. Cap10의 SD만 121.910GB를 전체 통신량으로 해석하면 안 된다.

70% 첫 도달은 Cap10 R73/7500.90초, HSFL R73/5914.98초, Merge는200R 내 미도달이다. 3연속70% 이상 구간의 첫 시각은 각각 R73/7500.90초, R75/6076.16초다.

## 산출 및 재현

- [결과 디렉터리](../../../src/results/20261122_cap10_gpu1_comparison/): summary.csv, tta.csv, 세 normalized round CSV, review.json(원시 SHA 및 산출 SHA).
- [라운드 정확도](../../../src/results/20261122_cap10_gpu1_comparison/accuracy_vs_round.png), [가상시간 정확도](../../../src/results/20261122_cap10_gpu1_comparison/accuracy_vs_time.png), [100R 전체 통신](../../../src/results/20261122_cap10_gpu1_comparison/traffic_first100.png). 각 PDF도 제공한다. 좌측100R·우측 전체 구간을 구분한다.
- [생성 코드](../../../src/budget_mitigation/compare_gpu1.py). 기존 hsfl-keepalive 컨테이너 `/workspace/HSFL/src`에서 `CUDA_VISIBLE_DEVICES='' python -m budget_mitigation.compare_gpu1`로 실행했다. 기존 결과 덮어쓰기를 방지하므로 동일 출력 경로가 있으면 중단한다.
- 원래 각 방법의 네 표준 그림은 각 입력 실행의 standard_plots에 보존했다. 이번 추가 산출은 비교 전용이며 타임라인을 새 측정하지 않았다.

원시100/200R 연속성·누적시간 단조성·Merge SD-label payload 관계·두 CSV round 정렬 검사와 원시 재합산을 통과했다. 시간 그림을 시각 확인했다. 기존 학습 소스·입력·원시 결과를 변경하지 않았다.
