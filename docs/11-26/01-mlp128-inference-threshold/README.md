# A2-MLP128 R100 추론 임계값 진단

사용자 요청 T0–T4만 비교했다. Training threshold=.5, seed42 R100 Global Backbone/Client별 Local Aux/Server 및 고정 Test 10000장은 동일하다. 추가 학습·모델추론·threshold 자동선정·설정변경은 없다. 기존 checkpoint reload 검증에서 R100 저장 logits/entropy 오차0·정수지표 exact가 확인되어, 해당 paired NPZ에 normalized H>tau Server/그 외 Aux만 적용했다.

|조건|추론 tau|EE|Server 비율|Server만정답|Aux만정답|Local-only 대비 순정답|
|---|---:|---:|---:|---:|---:|---:|
|T0|.5|85.14%|2.40%|53|65|−12(−.12%p)|
|T1|.05|76.02%|51.75%|623|1547|−924(−9.24%p)|
|T2|.1|78.46%|41.52%|581|1261|−680(−6.80%p)|
|T3|.2|81.58%|28.22%|489|857|−368(−3.68%p)|
|T4|.3|84.16%|14.94%|306|416|−110(−1.10%p)|

Server만/Aux만정답은 각 임계값에서 **실제로 Server로 라우팅한 부분집합**의 공동정오답이다. 같은 모델의 전체 Test 공동정오답 수는 임계값으로 바뀌지 않는다. Local-only8526/10000=85.26%, FullServer6481/10000=64.81%. EE정답=8526+Server만정답−Aux만정답을 모든 조건에서 검증했다. T0는 기존8514정답/240routed를 정확히 재현했다. Client별50행도 별도 기록했다.

요청한 낮은 임계값 모두 현재.5보다 EE가 낮으며 모든 조건에서 서버순기여가 음수다. 현 checkpoint에서 추론전송을 늘리는 것만으로 협력이 개선되지 않았다. 서버 학습량 부족이 원인인지는 이 실험만으로 인과 확인할 수 없다. 단일 checkpoint/seed의 사후 Test 진단이며 새 배포 임계값 선택에는 별도 validation이 필요하다. 이전 last10 offload2.575%와 이번 R1002.40%를 구분한다.

산출은 `src/results/20261126_mlp128_inference_threshold/`의 `review.json`(원 NPZ/checkpoint/replay SHA), `threshold_metrics.csv`, `client_metrics.csv`, `threshold_comparison.png/pdf`. 재현 코드는 `src/lightweight_aux/evaluation_threshold_sweep.py`다. 기존 frozen source/input/모델/결과는 읽기만 했다.
