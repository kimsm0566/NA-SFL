# 연산 성능비 보정 VGG5 본학습 — 방법별 최대 7시간

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


**2026-11-14 현재 결과:** NA-SFLv6는37R 완료(최고67.20%/R34,마지막66.63%) 뒤 다음round에서 시간 맞춤 대기의 종료가 허용 오차를 넘어11/13 17:01KST 실패했다. 완료R1~37 학습+FedAvg는13,745.621초,평균큐88.613개·비어있지않음86.947%다. **SplitFedV2는 오류 후속 차단으로 미시작**이며 비교 미완료다. 원래 failed 상태·입력·원시/모델은 보존했고 이번 조회에서 재개하지 않았다. [현재 수치·오류·네 그림](../../11-14/01-calibrated-vgg5-partial-results/README.md)을 우선하며 아래는 당시 설정/시작 이력이다.

2026-11-13 사용자 지시로 NA-SFLv6 → SplitFedV2를 GPU0에서 fresh 순차 실행한다. 최고 공식 Test 정확도를 30회 연속 갱신하지 못하면 종료하며, 동률은 미개선이고 조금이라도 상승하면 카운터를 0으로 리셋한다. 75% 목표 종료는 해제한다. 각 방법의 wall 제한은 **25,200초(7시간)**다. 평가·보고·저장을 포함하는 기존 종료 clock을 유지하며, 취소·drain·최종 산출 정리에는 추가 시간이 걸릴 수 있다. 주 비교 그래프의 시간은 누적 학습+FedAvg로 평가·보고·저장을 제외한다.

결과 묶음: [20261113_calibrated_vgg5_patience30_gpu0 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1525). 현재 상태는 [status.json — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1526)이 우선이다. 시작은 완료를 뜻하지 않는다.

**13:01KST 본학습 시작 확인:** 관리자 PID1739731, NA-SFLv6 child1739739이며 GPU0의 실제 CUDA compute process를 확인했다. v6의 별도 GPU 준비와 학습 상태/RNG 불변 검사도 통과했다. SplitFedV2는 v6 정상 종료·산출 감사·GPU0 재확인 후 실행한다. 두 방법 완료 결과는 아직 없다.

새 FedOptima VGG5(Pool2개/FC4096→128→10/Xavier), 100명×500장/B128/마지막116, cut2, Dirichletα=.5, seed42, Adam.001, 기존 v6 Hybrid/Proto+SD10%/W2를 유지한다. [완료한 1R 검증](../../11-12/09-compute-capacity-calibration/README.md)의 학습 소스를 바이트 동일하게 복사하고 출력 경로와 종료 상한만 바꾼다. 공통 연산 배율8192, 실제 연산 guard max(5%,2ms), 깨우기 포함 guard max(5%,20ms), 동일 고정 Server worker/stream의 별도 복제 모델 준비와 실제 학습 상태·RNG 불변 검사를 유지한다. 네트워크는 Fast100/100·Slow20/50Mbps, RTT10ms·매round±10%로 그대로다. 물리 GPU 성능 측정이나 절대20TFLOPS 재현이 아니며, 이전 보정 전 결과와 시간 조건이 다르다.

FedOptima와는 종료 규칙을 맞췄다. 이번 실행 대상은 두 native 방법이며 FedOptima 자체의 보정 학습은 포함하지 않는다. GPU1은 사용하지 않는다. 각 child 직전 GPU0 UUID·compute process 없음·사용률0%·가용80% 이상을 확인하고, 사용 중이면 기다리지 않고 skip한다. 기존 source/모델/registry/원시 결과를 보존한다. strict 연산 오차 또는 실제 오류 시 후속 방법을 시작하지 않는다.

실행 전에는 소스 동일성·설정 차이·30회 미개선/동률/새 최고 리셋·75% 초과 무종료·25,200초 경계·기존 모델 SHA를 확인한다. 실제 모델 연산은 기존 keepalive 컨테이너의 GPU0만 사용한다. 같은 학습 소스·조건의 직전 두 1R 실제 검증을 재사용하고 GPU 회귀 suite나 별도 반복 Smoke는 실행하지 않는다.

종료 시 각 native 실행의 `standard_plots/`에 라운드–정확도, 원시 시간–정확도, 대표 라운드 타임라인, 최대 큐 스냅샷 PNG/PDF와 manifest가 자동 생성된다. 별도 `comparison/accuracy_vs_round`와 `comparison/accuracy_vs_time`은 두 방법을 한 축에 겹치며 시간축은 학습+FedAvg다. 대표 round는 학습시간 중앙값에 가장 가까운 실제 round, 큐는 완전수신→실제 서비스 대기로 처리·전송 중을 제외한다. deadline의 미완료 tail이 있으면 완료 round만의 큐 최대임을 명시한다. 실패 시 충분한 완료 계측이 있으면 별도 실패 표시 네 그림을 생성한다. 정확한 실행별 네 그림 경로는 종료 후 `audits/{method}.json` 및 native manifest에 기록된다.

```bash
docker exec -d -w /workspace/HSFL/src/results/20261113_calibrated_vgg5_patience30_gpu0 \
  -e CUDA_VISIBLE_DEVICES=GPU-7d535c37-129f-638e-71e0-06eeae4751f5 \
  -e PYTHONDONTWRITEBYTECODE=1 hsfl-keepalive \
  sh -c 'exec python -u supervisor.py > supervisor.log 2>&1'
```

이미 시작된 묶음에는 위 명령을 중복 실행하지 않는다. 학습 중 source·관리 Python·YAML·settings와 SHA 동결 입력을 수정하지 않는다. 현재 상태와 로그만 읽는다.
