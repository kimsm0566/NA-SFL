# VGG5·100명 NA-SFLv6 시간 증가 점검

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


2026-11-12 기존 완료 원시 로그와 당시 동결 소스만 읽어 확인했다. 활성 IID 학습이나 동결 코드는 변경하지 않았고 새 GPU/모델 실행 또는 CPU 프로파일링은 하지 않았다.

총 시간 차이에는 서로 다른 라운드 수(α=.1 v6 188 / SplitFedV2 46, α=.5 v6 82 / SplitFedV2 64)와 학습 구간 밖의 시간 증가가 함께 들어 있다. α=.1 v6는 Early Stopping 정책을 도중에 추가했다.

α=.5의 **동일한 첫64라운드** 비교:

| 구간 | SplitFedV2 | NA-SFLv6 |
| --- | ---: | ---: |
| 학습 구간 평균 | 26.007초 | 26.174초 |
| 학습·FedAvg·평가 구간 평균 | 31.679초 | 31.848초 |
| 실제 누적 elapsed / 64 | 39.247초 | 47.263초 |
| 마지막 공식 평가까지 elapsed | 2,511.824초 | 3,024.832초 |

위 학습 구간은 `training_wall_s_debug_only`로 실제 async 학습/통신/완료 검사를 포함하며 순수 GPU kernel 시간이 아니다. 학습·FedAvg·평가 구간은 `round_wall_s_debug_only`다. 실제 누적 elapsed와 이 구간 합의 차이에는 이전 round의 checkpoint/progress/log 처리, 다음 round의 source 검사·network rate 적용, 초기 배포/평가 등이 포함된다. 각 항목별 직접 타이머가 없어 잔차 전체를 로그 저장 시간으로 단정할 수 없다.

α=.1 v6는 첫10회 실제 관측 간격 평균35.385초에서 마지막10회120.810초로 늘었지만, 마지막10회 학습 구간은25.984초, 학습·FedAvg·평가 구간은32.812초다. 전체188R에서는14,473.733초 중8,409.620초가 위 라운드 구간 합 밖이다. 그러므로 전체 시간을 모델 학습/통신 성능만으로 해석하면 안 된다.

코드상 누적 기록 처리의 주요 비용 발생 지점:

- 동결 `utils/na_sfl_train.py`의 `_progress_files()`는 매 round마다 **전체** `rounds`, `job_records`, `aggregation_records`, `execution_boundaries`, `server_batch_records`를 다시 CSV/JSON에 쓴다.
- v6는 같은 함수에서 `write_proto_artifacts`와 `write_pipeline_artifacts`도 실행하며 누적 전체 round/job을 다시 순회·집계·직렬화한다. SplitFedV2는 이 두 추가 분기에 들어가지 않는다.
- 매 round 저장하는 `checkpoint_payload()`에도 누적 job/round/aggregation/boundary 기록이 포함된다.
- 이 작업들은 해당 round의 elapsed/round wall을 기록한 뒤 수행되므로 이후 평가의 누적 시간에 포함된다. 순수 학습 시간은 거의 일정한데 실제 평가 간격이 증가하는 패턴과 부합한다. **정확한 함수별 시간 기여는 아직 직접 측정하지 않았다.**

원시 실제 elapsed를 임의로 보정하거나 기존 그래프/정확도를 덮어쓰지 않는다. 향후 기록 경로를 개선한다면 신규 이벤트만 append하고, 누적 전체 통계·보고는 종료 후 생성하는 방식으로 학습/통신과 별도로 검증해야 한다.

후속 요청의 [두 방법별 대표 라운드 타임라인·최대 대기 큐 스냅샷](../04-round-queue-comparison/README.md)은 α=.5의 각 완료 실행 전체(SplitFedV2 64R, v6 82R)에서 선정했다. 위 첫64R 평균과 선정 범위를 구분한다.

[전체/동일 round 수치 JSON — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1420) · [요약 CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1421) · [당시 공통 기록 코드 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1422) · [Pipeline 누적 집계 코드 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1423).
