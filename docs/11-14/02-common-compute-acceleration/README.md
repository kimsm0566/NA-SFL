# Client·Server 공통8배 가속 짧은 검증

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


사용자가6분/round를 줄이기 위해 Client와Server를 함께 빠르게 하도록 요청했다. 기존 시간제어에서 양쪽 목표시간에 공통으로 곱하는 `time_scale`만8192→1024로 낮추어 두 방법의 연산 목표를8배 빠르게 한다. 같은 reference Server20/Client1~2와 목표성능비13.321861을 유지한다. 실제 연산/깨우기 허용 오차·strict종료·별도 동일worker준비는 변경하지 않는다. 기존 네트워크 유지 선택도 그대로 적용한다.

한 가지 배율만 바꾸는 짧은 확인이다. [새 사본 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1542)에서GPU0에 v6→SplitFedV2 각1R을 실행하고 네트워크가사용중이면 시작하지 않는다. 본학습은 자동 시작하지 않는다. 가속한 목표보다 실제 연산이 늦거나 기존 오차검사를 넘으면 거절하며, 오래된 결과와 입력은 보존한다. 별도 GPU 회귀suite는 실행하지 않는다. 충분한 원시 계측이 있으면기존 공통4그림과 두 방법 정확도 합본을 생성한다.

기존37R 원시 기록에서 대기 전wall은ClientF평균4.382ms/B8.412ms,Server11.076ms다. 기존 속도로 측정한Server14,800건 중1024배율의실제연산허용치를넘을것으로계산되는것은1건이다. 이 사후계산은낮은배율의실제동시실행을보장하지않으므로실제GPU/Mininet검증을한다. Client/Server양쪽을같이빠르게해도네트워크·집계·평가·호스트비용은같이줄지않으며전체round8배단축을약속하지않는다. 연산대비통신비중과도착순서/큐도달라지므로새조건결과로분리한다.

현재상태는 [status.json — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1543), 측정값은완료후같은폴더의 `summary.csv`·`analysis.json`, 그래프는 `comparison/` 및각native `standard_plots/`에서확인한다. 기준6분은이전37R의학습+FedAvg평균371.503초이며원시elapsed와혼합하지않는다.
