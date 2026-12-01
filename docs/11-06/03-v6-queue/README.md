# NA-SFLv5.5/v6 명칭과 v6 서버 큐·라운드 흐름

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


최초 작성일: 2026-11-06 (Asia/Seoul).

사용자 지시로 **SD-only10%를 NA-SFLv5.5**, **Pipeline C를 NA-SFLv6**으로 부른다.
기존 method/config/run ID·결과 경로·원시 로그·snapshot·manifest는 보존한다.
이전 문서/그래프의 SD-only10%와 Pipeline C는 각각 v5.5와 v6의 당시 이름이다.

| 표시 이름 | 기존 표시 이름 | 실제 method | Slow0·5번 동작 |
|---|---|---|---|
| NA-SFLv5 | Prototype+Random SD10% | `na_sfl_proto_random_sd` | 전체배치 Prototype+Random SD10%, SD0.8/Proto0.2·DualBN |
| NA-SFLv5.5 | SD-only10% | `na_sfl_random_sd_only` | Random SD10%만, SD CE1.0·Prototype 없음 |
| NA-SFLv6 | Pipeline C(`w2_accum2`) | `na_sfl_trainer_sender_pipeline` | v5의Prototype+SD10% 유지, 두 Forward/두 gradient 누적/Client Step1회 |

v6는 v5를 확장한 조건이다. v5.5의 Prototype 제거 구조에 파이프라인을 더한 조건이 아니다.
Fast8명은 세 버전 모두 전체 SD를 전송한다. 테스트는 전원 원본 SD다.

## 서버 큐에 몇 개가 쌓였나

v6 완료100round/24,000Jobs의 실제 시간 구간을 CPU로 재집계했다.
**Job 하나는 한 Mini-batch의 요청**이다. Fast는 전체 SD+label, Slow는
전체배치 Prototype+선택 SD13개(B56이면6개)를 하나의 HYBRID_JOB으로 보낸다.
Job 수와 이미지 수, 개별 Tensor 수를 구분한다. 아래 큐는 처리 중인 Job을 제외한다.

| 항목 | 완전수신→서비스시작 대기 | 실제 FIFO deque 대기 |
|---|---:|---:|
| 최대 대기 Job |7|7|
| 시간 가중 평균 |0.243833개|0.208720개|
| 대기0개인 학습시간 비중 |82.2876%|85.0774%|
| 대기0~1개인 학습시간 비중 |94.9223%|95.4498%|
| 비어 있지 않을 때 평균 |1.376620개|1.398684개|
| Job당 평균 대기 |83.958ms|71.868ms|
| 대기7개였던 전체 누적시간 |0.132894초|0.084881초|

기존 보고서의 큐는 반열린 구간 `[sd_receive_complete_s,server_start_s)`로,
수신 후 검증·admission·장치 staging을 포함한다. 실제 Python deque는
`[enqueue_s,dequeue_s)`만 세므로 평균과 비어 있는 비율에 차이가 있다.
이미 처리 중인 Job과 아직 전송 중인 SD는 두 정의 모두 제외한다.
평균은100round 학습 구간8,263.800초에 대한 시간 가중 평균으로, 특정 순간의 fractional Job을 뜻하지 않는다.

라운드별 최대치의 분포는 최대3개인25round,4개인56round,5개인14round,
6개인4round,7개인1round다. 중앙값은4개이며95/100round의 최대치가3~5개였다.
**전체 실험 최대7개는 첫 라운드에서만** 관측됐다.

![큐 길이 시간 분포 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1005)

대기 큐가0이어도 Server는 이미 꺼낸 Job을 처리하고 있을 수 있다.
그러므로 큐0 비율82.29%와 기존 Server 모델 idle64.72%를 같은 지표로 해석하지 않는다.

## 가장 많이 쌓인 실제 순간

첫 라운드 **4.152800초**를 선택했다. 이 순간 실제 FIFO에7개가 대기했고
Server는Client4의첫배치를 처리하고 있었다. 대기순서는C0/B2→C5/B2→C3/B2→
C9/B2→C8/B2→C6/B2→C7/B2다. 그림의B1/B2는사람이읽기쉽게1부터표기한다.
원시`local_batch_index`는0부터시작한다.

[최대 큐 실제 시점 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1006)

회색은 완전수신 후 계산을 기다리는 시간, 파랑/주황 막대는 해당 Job의 실제 Server 서비스 구간이다.
빨간 점선에서 **7개 대기+1개 처리 중**이다. 동시에8개를 Forward/Backward하는 그림이 아니다.
대기7개 구간은 첫 라운드의2.948866~2.977043초와4.100442~4.205158초이며,
두 구간 합이0.132894초다. 두 번째 구간 중 실제 FIFO도7개인 시점을 위 스냅샷으로 골랐다.

## 한 라운드에서 SD가 도착·처리되는 흐름

v6는 Client10명×24Jobs=240Jobs/round다. Fast192개 SD_JOB과Slow48개 HYBRID_JOB을
같은 공유 Server에서 완전수신 순으로 처리한다. 이미지 방문수30,000/round와
서버가 실제로 받는 원본 SD24,610개/round를 구분한다.

1. Client는 같은 파라미터에서첫배치를Forward하고SD1을송신FIFO에넣는다.
   전송완료를기다리지않고두번째Forward를진행해SD2도넣는다.
   Client당UL Sender는1개이므로두UL을서로병렬화하지않는다.
2. 각Client의독립TCP링크에서전체payload를받은순간도착ticket을기록한다.
   검증시간차이로뒤의작은Job이앞의큰Job을추월하지않도록ticket순admission을지킨다.
   실제100round의도착순서와서비스순서를모두대조했다.
3. Server는FIFO에서Job하나를꺼내F/B/Adam1회를진행하고gradient를해당Client로반환한다.
   v6는Server Concat을쓰지않으며여러Job이쌓여도하나씩처리한다.
4. Client Trainer는두Job의gradient를각1/2로Backward누적한후Adam을한번한다.
   그다음두배치그룹을시작한다. Server240Steps/round, Client합120Steps/round다.
5. 전원24Jobs가끝나고송수신/Server queue/Client graph가drain된뒤FedAvg와평가로진행한다.

Client당최대in-flight2는그Client의미완료Job수제한이다. 모든Client의SD가항상20개씩Server큐에
쌓인다는뜻이아니다. 미완료Job에는UL중,Server처리중,gradient DL중,Client응답대기등도포함된다.

## 평소에 가까운 실제 라운드: Round33

학습시간이100round 중앙값에가장가까운round를정확도·큐최대치와무관하게선택했다.
Round33의학습시간은82.818709초이고, 평균대기0.218642개/최대4개였다.

[실제 Round33 시간축 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1007)

- 맨위삼각형은각Job의**완전수신시각**이다. 파랑은Fast fullSD, 주황은Slow Hybrid다.
- 가운데막대는공유Server의실제F/B/Adam서비스다. 빈틈은해당서비스를수행하지않는시간이다.
  gradient송신/준비등이있을수있어물리GPUidle로바꿔읽지않는다.
- 맨아래는완전수신후아직서비스를시작하지않은Job수다. 도착이겹치면잠깐증가했다가비워진다.
- Slow마지막Job은50.031828초에도착해50.087298초에서버처리가끝났고,
  Slow Client의마지막업데이트는51.234571초에완료됐다.
- Fast마지막Job은80.405240초에도착해80.475336초에서버처리가끝났고,
  마지막Client업데이트는82.775192초였다. 따라서이round에서도Slow가Fast종료를기다렸다.

전체100round에서Job당Server서비스구간평균은0.128668초였다.
학습구간전체를분모로한Job도착률은평균2.904233Job/초다. 이평균을고정간격도착이나
서버최대처리성능으로해석하지않는다. 실제시간축은묶음도착과빈구간이반복되는패턴이다.

## 새 버전명을 반영한 전체 비교

기존9조건의정확도·시간·idle숫자는그대로두고표시이름만반영한새그림이다.
이전결과묶음과이전그림은수정하지않았다.

[v1~v6 정확도 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1008)

[v1~v6 idle — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1009)

[새명칭비교CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1010) ·
[전체실험상세수치의이전명칭기록](../02-all-experiments/README.md).
SplitFed A5000/NA RTX5000,고정/±10%링크,단일seed등비교제약은그대로다.

## 근거와 검증

- 원시v6의`per_job.jsonl`, `round_metrics.json`, `server_batches.json`, `config.json`을
  원래manifest SHA256과대조하고동결source121개/활성source121개불변을확인했다.
- 모든24,000Jobs의완전수신→검증/admission→FIFO dequeue→서비스시작/끝경계를사용했다.
  큐구간은반열린구간으로동일시각도착/출발의가상추가적재를만들지않았다.
- 각라운드queue입출력균형·시간분포합·Little법칙적분(`sum(wait)/training_wall`)·FCFS·
  individual정책·7대기/1처리스냅샷을검증했다. 새학습/재평가/GPU회귀suite는없다.
- 현재코드의`utils/deit_async.py`의`admit`/`server_work`,
  `utils/na_sfl_transport.py`의`_receive`도착ticket/admission,
  `utils/na_sfl_batch.py`의`take_ready_batch`와동결source를대조했다.

[요약·명칭·분포·최대순간JSON — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1011) ·
[명칭map — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1012) ·
[100round큐통계 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1013) ·
[시간축구간CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1014) ·
[Round33 Job별시각 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1015) ·
[입출력hash — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1016).

각PNG와같은이름의PDF도동일결과폴더에저장했다. 기존컨테이너에서GPU를숨긴inline CPU분석과
Matplotlib만사용했으며, 일회성`.py/.sh`나새학습실행기를만들지않았다.
