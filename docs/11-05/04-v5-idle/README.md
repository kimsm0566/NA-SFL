# NA-SFLv5 Client·Server idle 분석

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


최초 작성일: 2026-11-05 (Asia/Seoul)

사용자가 v5의 Client/Server idle 비율을 요청했다. 대상은 **Prototype+Random SD10%의 완료된
v5 100round**다. 진행 중인 Prototype 제거 조건과 구분한다. 원시 결과는 변경하지 않았고,
새 GPU 실행·재평가·학습 소스 변경 없이 기존 컨테이너에서 CPU로 집계했다.

## 결과

라운드별 학습 구간 합10,230.243초(평균102.302초/round)를 분모로 사용했다.
초기 모델 배포, FedAvg, 평가, 라운드 사이 보고서 작성은 제외한다.
각 그룹의 값은 Client당 평균이며100round의 시간을 합친 후 비율을 계산했다.

| 대상 | Busy | Idle | Busy/round |
|---|---:|---:|---:|
| Fast8명 |20.69%|**79.31%**|21.169초|
| Slow0·5번 |20.73%|**79.27%**|21.204초|
| Server 모델 연산 기준 |27.77%|**72.23%**|28.413초|

Client busy는 Forward시작→activation준비, activation준비→SD host staging시작의
Proto/샘플 선택/packet준비, Backward시작→compute완료를 합했다.
**가정한 F0.3/B0.6초 연산 pacing도 busy에 포함**한다.
Server 모델 연산 기준은 기존 v5 보고서와 같은 CUDA Event F/B/Adam 시간이다.
물리 공유 GPU의 utilization이나 실제 하드웨어 전체 idle을 뜻하지 않는다.

| Client당 평균/round | Fast | Slow |
|---|---:|---:|
| 연산·준비 |21.169초|21.204초|
| SD host staging→Backward시작 대기 |76.412초|36.046초|
| 마지막 학습 완료→round drain 대기 |3.324초|43.610초|
| 데이터 준비·시작·관리 등 나머지 idle |1.396초|1.442초|

대기 항목은 서로 중복되지 않는다. SD host staging→Backward시작에는 UL뿐 아니라
직렬화·수신 검증·Server queue/service·gradient DL이 포함되므로 순수 네트워크 시간으로 해석하지 않는다.
Slow는 Prototype+SD10%로 전체 SD보다 통신량이 작아 먼저 끝나고 Fast를 기다리는 시간이 길다.
전원의 연산 pacing과 local24updates는 같아 전체 학습 구간을 기준으로 한 idle 비율은 비슷하다.

Server의 실제 `server_start_s→server_end_s` 처리 구간 전체(검증/준비/CPU overhead 포함)를 busy로
세는 보조 정의에서는 idle이 **70.61%**다. 이는 큐가 비어 있던 시간만을 뜻하지 않는다.
주 결과72.23%는 기존 보고서와 동일한 모델 연산 기준이다.

## 근거·검증

- [분석 요약·정의 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0951)
- [Client10명 수치 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0952)
- [Fast/Slow 평균 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0953)
- [1,000개 Client-round 분해 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0954)
- [Server 모델/처리 구간 두 정의 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0955)
- [입력7개·출력6개 hash — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0956)

원시100round/24,000Jobs와1,000Client-round의 시간 순서·Client single-in-flight·Server 처리 구간
비중첩·각 대기 분해의 비음수·총합 일치를 확인했다. 기존 `per_round.csv`의 Server CUDA 시간 합,
`per_client_round.csv`의 round-end wait를 재현했고 원래 manifest와 입력7개 hash의 분석 전후 일치를 확인했다.
일회성 .py 파일이나 새 학습 checkpoint는 생성하지 않았다.

## FedAvg 모델 전송까지 포함한 후속 집계

2026-11-05 사용자 후속 요청으로100번의 모델 업로드·집계·배포·optimizer reset을
학습 구간에 더했다. 평가, 최초1회 모델 배포, 라운드 사이 설정/보고서 시간은 계속 제외한다.
모델도 기존 독립 Mininet 링크의 대역폭·RTT·round별 변동 설정을 적용받는 실제 TCP frame으로 전송된다.
실제 무선 채널에서 측정한 값으로 해석하지 않는다.

| 대상 | 학습 구간만 Idle | FedAvg 전체 포함 Idle |
|---|---:|---:|
| Fast8명 Client당 평균 |79.31%|**79.74%**|
| Slow0·5번 Client당 평균 |79.27%|**79.71%**|
| Server 모델 연산 기준 |72.23%|**72.81%**|

기존 busy 정의를 유지했다. 모델 전송 중 F/B/Adam 학습을 하지 않는 시간은 idle이다.
FedAvg의 CPU 평균 연산0.753초/100round까지 Server busy에 넣는 보조 정의에서는 **72.80%**다.
평가를 idle로 더한 값이 아니다.

| 라운드당 평균 | 시간 |
|---|---:|
| 기존 학습 |102.302초|
| 모델 업로드 단계 |1.436초|
| 집계 모델 다운로드 단계 |0.738초|
| FedAvg 전체(위 전송·평균·reset 포함) |2.182초|
| 학습+FedAvg |104.485초|

`aggregation_wall_s`에는 업로드/다운로드가 이미 들어 있으므로 중복해서 더하지 않았다.
10명은 병렬 전송하므로 Client별 전송 시간을 합한 대신 실제 단계 wall을 사용했다.
전송 단계 wall에는 연결·직렬화·검증·모델 로드 overhead도 포함된다.

Client당 전송 state payload는 **2,709,328bytes(약2.71MB)**이며 Client측 모델만 FedAvg한다.
공유 Server측 모델은 전송하지 않는다. 따라서 모델 전송을 포함해도 Idle 변화는 약0.43~0.58%p다.
평균 연산·reset·그 밖의 FedAvg 관리 시간을 제외하고 업로드/다운로드 단계만 더하면
Fast/Slow/Server는79.7376/79.7041/72.8041%다.

[후속 결과·정의 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0957) ·
[그룹별 비교 CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0958) ·
[Server 정의별 CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0959) ·
[라운드별 시간 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0960) ·
[입출력 hash — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0961).

원래 manifest와 입력6개 불변,100round 업로드/다운로드 tag와각10개 Client 실제frame,
payload/wire 합·시간 포함 관계를 확인했다. 이전 분석/원본 실험 파일과 활성Python/YAML은 변경하지 않았다.
