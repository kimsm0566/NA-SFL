# C 감소 정체·Monitoring Loss·Full-budget idle 감사

2026-11-29 사용자 요청에 따라 완료된 v2 A2/A3/A4의 controller_decisions.csv·client_metrics.csv·원시 monitoring/events를 CPU로 분석했다. 학습·추론·C/D 변경은 추가하지 않았다. 별도 A0 진단은 이 분석과 독립적이다. 산출은 `src/results/20261128_nasfl_v2_gpu0/controller_audit_20261129/`이며 재생성 소스는 [controller_review_20261129.py](../../../src/analysis/controller_review_20261129.py)다. 2026-11-30 문서 정리에서 코드 내용 변경 없이 src/analysis로 옮겼다.

## 감소·유지·복구와 사유

|방법|감소|유지|복구|실제 window 유지: Gap|CE|시간/다른 후보|
|---|---:|---:|---:|---:|---:|---:|
|A2|73|920|7|62|8|40|
|A3|66|924|10|61|10|43|
|A4|68|921|11|55|6|50|

각1000 Client-round 기록 중 warmup20·미완료관측790=810건은 감소 조건 평가 이전의 유지다. R7/12/.../97의19회×10Client=190건이 실제 판단이다. 사유는 첫 실패 Gate이므로 중복 조건을 모두 표현하지 않는다. Monitoring 부족/1% 하한 도달은 모두0건이다. R100 minimum은 A2 60–75%, A3 65–80%, A4 65–85%로 **모든 Client가65%인 것은 아니다**. A4 slow는모두65%, 전체평균71.5%다.

역사 시점의 실제 관측 links·Teacher 비율로 CPU predictor를 재실행해 before 시간 exact(1e-8초 이내) 확인 후 묶여 있던 time 사유를 분리했다. A2 시간 개선 없음27/다른 후보 선택13, A3 37/6, A4 28/22다. 후보 미선택은 개별 또는 전체eligible 공동 후보가 시간을 줄일 수 있지만 다른 후보가 더 큰 시간 개선을 보여 선택된 경우다. 원래 후보집합 밖의 부분그룹 조합까지 최적화했다는 뜻은 아니다.

복구 원인: A2 Gap만4/both3, A3 Gap만6/both4, A4 Gap만10/both1. CE만 악화에 의한 복구는 모두0건이다. A4의 11복구는 전부 Gap 변화율>5%이며10건은 CE변화율<=5%다. 따라서 CE악화가 주원인이라고 볼 수 없다.

## Loss 추이와 해석

Client별 G와 EMA, Server Monitoring CE와 EMA, **동일 Monitoring 표본의 Aux CE**를 각각 그림으로 제공한다. client_metrics의 auxiliary_ce는 전체Local CE여서 Monitoring Server CE와 직접 비교하지 않고 monitoring.json의 Aux CE를 읽어 사용했다.

마지막20R Client평균 G/ServerCE/AuxCE: A2 .1601/.2793/.2177, A3 .1564/.2736/.2177, A4 .1123/.2896/.2535. G=.05 이하이면 허용하는 절대조건은 후반 다수Client에서 충족되지 않아,5R상대개선>=5% 조건에 의존한다. 이는 학습 진행이 정체될 때 감소를 막는다. G는 mean(ReLU(CEserver−CEaux))로 meanCE의 차이와 다르다. A4 C5의 마지막20R G=.1727이지만 평균CE는Server.4957/Aux.4894로 차이가 .0062다. 한쪽 샘플에서 Server가 잘해 상쇄되는 부분을 G는 제거한다. 지표 오류라는 뜻은 아니지만 Server 전체 성능 부족과 동일시하면 안 된다.

Monitoring은 학습 도중 Local Backbone의 pre-step 표현에서 측정한다. Test는 라운드 후 Global Backbone·eval/BN으로 측정하므로 낮은 Monitoring CE가 Global Full-Server 정확도를 보장하지 않는다.

## 예산 감소 후 5R

감소 결정 t 직전5R(t−4..t) 평균과 이후5R(t+1..t+5) 평균을 비교했다. 완료관측 Trial은 A2 65/A3 66/A4 61개이며, 끝부분 미완료Trial은 제외한다. 평균 ΔServerCE는−.0789/−.0748/−.0833,ΔG는−.0386/−.0355/−.0361이다. 초기 학습 추세가 섞여 있으므로 인과효과가 아니다.

정체 구간 t>=52의 완료Trial만 보면 A2 10/A3 12/A4 19개다. ΔServerCE는−.00823/+.00892/−.01353,ΔG는+.00578/+.01675/+.00420다. A4 19개중9개가 다음판단에서복구됐지만,원시5R평균 ServerCE 증가Trial은4개다. EMA/상대Gap 기준의복구와원시평균CE증가를구분해야한다. 감소한 minimum5%p 중 실제 selected비율 변화는 Slack 때문에 전체기간 평균약−1.3%p, A4후반약−.82%p뿐이다. 따라서 이 기록으로65%보다 낮은 실제예산이 불가능하다고 증명할 수 없다.

## 100%에서 남는 idle

중간/빠른 Client는 세방법 모두100R 내내 실제전송100%다. 마지막20R mean idle은 A2 medium196.59/fast228.16초, A3 199.59/231.16초, A4 182.37/213.95초다. idle은 training drain까지의 동기화대기·집계제외다. Slack의 예산상한100%에 도달한 뒤에는 현재 구조에서 같은3000장의 추가고유SD가 없어 남은idle을 채울 수 없다. 반복학습/Replay/추가epoch는 현재알고리즘범위에없다. 여기서는 추가하지 않았다.

**판단:** 유지에는 Gap조건과 시간/후보조건이 모두 크게 작용하며 ServerCE 악화는 상대적으로 적다. 특히 A4 복구는 Gap주도다. 관측기반 안전조건이 작동한 것은 확인했지만65%를 학습상필수하한으로 해석할 근거는 없다. C가 보는Local train Monitoring과Global평가의차이를 A0표현진단과 함께 봐야한다.

주요 산출: decision_counts.csv, reason_counts.csv, window_reason_counts.csv, per_client_reasons.csv, time_gate_replay.csv, client_trends.csv, decrease_effects.csv, late_trial_review.json, late_client_summary.csv, full_budget_idle.csv, fig01–05 PNG/PDF, review.json/manifest.json.
