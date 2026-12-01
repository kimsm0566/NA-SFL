# v5 대비 Trainer–Sender Pipeline C 완료 결과

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


최초 작성일: 2026-11-06 (Asia/Seoul)

**C=`w2_accum2`의 GPU1 100round 실험은 2026-11-05 20:21 KST에 완료됐다.**
본학습은 17:32에 시작했다. `status=completed`, 100round 완료 감사 통과,
관리/학습 PID 종료와 Mininet `closed=true`, cleanup 오류0을 확인했다.
사용자 지시대로 B는 구현·실행하지 않았으며 A는 기존 v5 결과를 재사용했다.
이번 조회·분석에서는 새 GPU 학습·재평가·회귀 suite를 실행하지 않았다.

## 정확도와 시간

| 항목 | 기존 v5 A | Pipeline C |
|---|---:|---:|
| 마지막10round 평균 Test |68.633%|68.522%|
| 최종 Test |65.80%|67.55%|
| 최고 Test |71.44%(r98)|71.13%(r98)|
| 최초 Test 70% 이상 |r75|r82|
| 최초70%까지 실제 누적 시간 |8,646.863초|8,145.362초|
| 학습 시작부터 최종 평가까지 누적 시간 |11,622.244초|10,081.117초|
| 라운드당 학습만 |102.302초|82.638초|
| 라운드당 FedAvg 전체 |2.182초|2.183초|
| 라운드당 학습+FedAvg |104.485초|84.821초|

마지막10평균 차이는 −0.111%p다. 학습~최종평가 누적 시간은 **25분41초(13.26%)**,
라운드별 학습 구간은 **19.22%** 줄었다. 최초70% 도달 시간은8분21.5초 줄었지만
마지막10평균은 두 조건 모두70% 미만이다. 최초 crossing을 지속70% 달성으로 해석하지 않는다.
전체 누적 시간에는 평가·초기 준비·라운드 사이 관리가 포함되어 라운드 학습 시간 합과 다르다.

## Idle — 동일 정의로 CPU 재집계

Client busy는 각 Job의 `client_forward_start_s→sd_host_stage_start_s`와
`client_backward_start_s→client_compute_done_s` 구간 합집합이다.
F0.3초/B0.6초 pacing, Prototype/선택 준비와 그룹 Adam을 포함한다.
이전 v5 분석의 정의·결과를 재현한 후 C에도 같은 정의를 적용했다.
Client idle은 해당 학습 구간에서 이 busy를 뺀 시간이다.
Server 모델 idle은 Server F/B/Adam CUDA Event 시간 합을 뺀 비율이다.
물리 GPU 사용률이나 서버 큐가 비어 있는 비율을 나타내지 않는다.

| 대상 | v5 학습만 Idle | C 학습만 Idle | v5 FedAvg 포함 Idle | C FedAvg 포함 Idle |
|---|---:|---:|---:|---:|
| Fast8명 Client당 평균 |79.31%|74.31%|79.74%|74.97%|
| Slow0·5번 Client당 평균 |79.27%|74.24%|79.71%|74.90%|
| Server 모델 연산 기준 |72.23%|64.72%|72.81%|65.62%|

FedAvg 포함 비율은 분모에 실제 `aggregation_wall_s`를 정확히 한 번 더한다.
모델 UL/평균/DL/reset이 이미 이 시간에 포함되므로 전송 시간을 따로 더하지 않는다.
평가·최초 모델 배포는 idle 분모에서 제외한다.
Server 서비스 전체(CPU 준비 등을 포함)를 busy로 세는 별도 정의에서는 학습만 idle이
70.61→62.63%, FedAvg 포함71.23→63.59%다.

| Client당 라운드 평균 | v5 Fast | C Fast | v5 Slow | C Slow |
|---|---:|---:|---:|---:|
| 연산·로컬 준비 |21.169초|21.228초|21.204초|21.290초|
| 통신·응답 대기 중 연산하지 않는 시간 |76.412초|55.683초|36.046초|24.489초|
| 다른 Client 종료 대기 |3.324초|3.889초|43.610초|34.989초|
| 기타 idle |1.396초|1.838초|1.442초|1.870초|
| 합계(라운드 학습 구간) |102.302초|82.638초|102.302초|82.638초|

C의 Job별 통신 대기는 서로 겹치므로 구간 합집합에서 Client busy를 제거했다.
Gradient pending 시간을 그대로 더하면 연산과 겹치는 시간을 idle로 중복 집계하게 된다.
Trainer가 실제 Future에서 멈춘 시간만 측정한 C의 보조 지표는 Fast55.259/Slow24.356초다.
여전히 Slow는 먼저 끝나 Fast를 기다린다.

## 서버 큐·통신·메모리·업데이트

| 항목 | v5 A | C |
|---|---:|---:|
| 서버 큐 평균 대기(SD 완전수신→서비스 시작) |77.823ms|83.958ms|
| 같은 대기 P95 |267.916ms|309.315ms|
| 같은 대기 최대 |1.471초|1.283초|
| 서버 평균 큐 깊이 / 최대 |0.183 / 7|0.244 / 7|
| Server 모델 F/B/Adam 합/round |28.413초|29.157초|
| Server 서비스 전체/round |30.065초|30.880초|
| 전체 UL(모델 포함, decimal GB) |328.569917|328.570301|
| 전체 DL(모델 포함, decimal GB) |328.573528|328.573912|
| GPU peak allocated |8.198GiB|12.602GiB|
| GPU peak reserved |15.475GiB|15.475GiB|
| Client Adam Step 합 |24,000|12,000|
| Server Adam Step 합 |24,000|24,000|

SD/gradient float payload와 모델 전송량은 같고, C의 추가 프레임 metadata로
UL/DL 합계768,000bytes만 증가했다(약0.00012%). 표의 wire bytes는 애플리케이션 프레임을
포함하며 TCP/IP/링크 overhead를 포함한 NIC 총 byte는 아니다.
Queue 대기는 전체 SD/gradient 왕복 대기와 구분한다.

C에서 Client당 최대 in-flight/graph/미소비 완료 응답은 모두2, 송신 대기열 최대1을 확인했다.
서로 다른 Job의 모델 Forward CUDA 이벤트와 UL의 실제 교집합은 총733.616client-seconds,
시계 정렬 오차를 뺀 보수적 하한733.208client-seconds다.
이는10명×100round 합이며 전체 학습 wall 감소량과 일대일 대응하지 않는다.
두 그래프를 보유하면서 peak allocated가 약4.405GiB 증가했다.

## 비교 범위와 검증

- 동일 GPU1 UUID/seed42/Client·Server 초기값/CIFAR10/10×3000 분할/Dirichletα0.1,
  Adam0.001, 같은 ±10% 라운드별 링크 속도표·Slow 선택 SD 인덱스를 사용했다.
- Fast8명 full SD, Slow0·5는 전체배치 Prototype+Random SD10%, 전원 SD0.8+Proto0.2,
  MSEβ0.1/DualBN, 테스트는 원본 SD다. C는 SD-only 비교 실험과 다르다.
- C는 파이프라인과 2배치당 Client Adam1회의 누적 업데이트를 함께 적용한다.
  B를 제외했으므로 두 변경의 개별 인과 기여도를 분리하지 않는다. 단일 seed/live FCFS 결과다.
- 100round/24,000Jobs/300만 Client visits/선택 SD61,000개, 실제 SD2,461,000개,
  DualBN/Prototype·실제 TCP·drain은 자동 완료 감사를 통과했다.
- 이번 CPU 조회에서 묶음290artifact/동결121source, v5 36artifact/57source,
  C 49artifact/121source 및 실제 최종모델5개 hash를 재확인했다.
  활성121source 불변과48,000Job/2,000Client-round 분해 합계를 확인했다.

## 산출물

- [정확도 라운드 곡선 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0988)
  / [실제 시간 곡선 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0989)
- [idle·대기 분해 그림 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0990)
  / [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0991)
- [완료·비교 JSON — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0992)
  / [비교 CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0993)
  / [분석 입력·출력 hash — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0994)
- [원래 자동 완료 감사 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0995)
  / [현재 상태 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0996)

원시 학습 결과·config·snapshot·manifest와 활성 Python/YAML은 수정하지 않았다.
기존 컨테이너 `hsfl-keepalive`에서 `CUDA_VISIBLE_DEVICES=`인 inline Python으로
기록된 interval을 union하고 hash를 검사했다. 일회성 `.py/.sh` 파일은 만들지 않았다.
