# 분포 비교의 남은 네 실험 재개

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


작성일: 2026-11-12

**15:35 KST 완료:** IID 세 방법의 실제 완료 결과는 [기존 VGG5 IID 완료 보고](../07-vgg5-iid-results/README.md)를 따른다. SplitFedV2 43R/최고76.62%, NA-SFLv6 53R/74.74%, FedOptima11비동기관측/19.32%다. 아래 시작·진행·미실행 표는 당시 이력이며 현재 상태가 아니다. 새 VGG5/patience30는 이 결과에 적용하지 않았다.

**14:20 KST 수정 후 재개:** 별도 관리 사본 `recovery_01`에서 IID v6 → SplitFedV2 → FedOptima를 시작했다. 관리 PID1449454, 첫 IID v6 child1449493, 실제 GPU0 CUDA PID1917372를 확인했다. 현재 완료 여부는 [새 상태 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1395)를 따른다. 아래 14:12 중단 기록과 원래 failed 상태는 보존한다.

수정은 학습 소스가 아닌 보존 메타데이터 입력에 한정했다. `checkpoint_compat.py`는 기존 파일·registry의 SHA를 먼저 확인하고 누락된 bytes만 새 사본에 보완한다. 기존 bytes나 hash가 틀리면 거절한다. IID FedOptima의 새 wrapper는 `preserved_checkpoint_snapshot` 경로만 이 사본으로 바꾸며 원래 설정/학습 알고리즘/종료 조건은 유지한다. v6/SplitFedV2는 원래 worker를 그대로 호출한다. 새 관리기는 대상 GPU0가 사용 중이면 실행하지 않고 중지한다.

α=.5 FedOptima의 저장된 최종 모델은 GPU 연산 없이 역직렬화하여 **6,558개 텐서 유한성**, checkpoint control과 15개 공식 평가 로그의 완전 일치, 100노드 네트워크 정리, 당시 소스99파일·기존 그림8개 SHA를 확인했다. 따라서 학습은 반복하지 않는다. 기존 `status=failed`는 바꾸지 않고 별도 [복구 근거 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1396)로 구분한다. 종료 예외 뒤 저장되지 못한 `communication.json`/`compute_events.json`의 상세 집계는 복원했다고 주장하지 않는다.

모델 없는 **15개 제어 검사**가 통과했고, 독립 검토에서 지적된 취소 시 실패 그림 누락도 회귀 검사 후 수정했다. 기존680파일/보호모델14개와 새 관리12파일을 SHA로 고정했다. 활성 동결 Python/설정/관리 입력은 수정하지 않는다. 별도 재개 명령은 컨테이너 `/workspace/HSFL/src`에서 `python -u results/20261112_vgg5_100_distribution_resume_gpu0/recovery_01/run.py`이며 현재 실행 중이므로 중복 실행하지 않는다.

- [검증 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1397) · [15개 검사 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1398) · [독립 검토 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1399)
- [분포별 알고리즘 합본 라운드/시간 그래프](../02-algorithm-comparison/README.md): 이후 정확도 보고는 사용자 지정 세 방법을 한 축에 겹친 그림을 사용한다. PiPAR는 같은 VGG5·100명 학습 결과가 없어 제외했다.

**14:12 KST 상태 조회: 전체 비교는 미완료다. α=.5의 v6/SplitFedV2는 완료, FedOptima는 15회 평가 뒤 Early Stopping 조건을 충족했지만 종료 보존 검사 오류로 실행 상태가 `failed`다. IID 세 방법은 미실행이다.** 13:38:19에 관리기가 오류로 종료했고, 조회 시 관리/학습 PID와 GPU compute process는 없다. 자동 대기나 재개는 등록되지 않았다.

| 분포 | 방법 | 공식 평가 수 | 마지막 정확도 | 최고 정확도 | 마지막10 평균 | 마지막 평가까지 elapsed | 상태 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| α=.5 | NA-SFLv6 | 82 | 67.96% | 71.86% | 70.244% | 4,222.647초 | 완료/Early Stopping |
| α=.5 | SplitFedV2 | 64 | 72.17% | 73.43% | 72.166% | 2,511.825초 | 완료/Early Stopping |
| α=.5 | FedOptima | 15 | 11.01% | 19.86% (평가5) | 15.167% | 379.244초 | 학습 종료 후 보존 검사 실패 |
| IID | 세 방법 | 0 | — | — | — | — | 미실행 |

FedOptima의 평가 단위는 완료 local visit 50,000개마다의 비동기 관측이다. 위 elapsed는 마지막 공식 평가까지이며 모델 저장·종료 정리는 제외한다. FedOptima는 797,500 visits·Server 1,902 steps를 기록했다. 최고 정확도 갱신 없는 10회 연속 평가로 `should_stop=true`가 된 뒤 `save_final()`의 기존 모델 보존 검사에서 `KeyError: 'bytes'`가 발생했다. `protected_checkpoints_before.json`의 기존 8개 항목에는 path/sha256만 있고, 후속 3개 항목에만 bytes가 있다. 학습 오류나 GPU 메모리 부족으로 종료된 것은 아니다.

자체 `checkpoints/final.pt`(41,942,380 bytes)는 오류 전에 생성됐다. 이번 조회는 존재/크기만 확인했으며 재평가나 체크포인트 복구를 수행하지 않았다. 기존 failed 상태·원시 로그·동결 소스는 그대로 유지했다. IID로 이어지려면 이 보존 메타데이터 호환 문제와 완료 감사를 먼저 처리해야 한다.

FedOptima 실패 표시 표준4종의 PNG/PDF 8개를 manifest SHA와 대조했다. 시간축은 마지막 완료 공식 평가까지, 큐 최대치는 완료 관측 window 내 계측값이며 종료 tail을 포함한 전체 최대라고 해석하지 않는다.

- [평가 관측/정확도 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1400)
- [실제 누적 시간/정확도 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1401)
- [대표 관측 window 타임라인 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1402)
- [최대 대기 sample buffer 스냅샷 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1403)

완료된 v6/SplitFedV2의 네 그래프씩은 [11월11일 결과표](../../11-11/01-distribution-comparison/README.md)에 있다.

아래는 재개 당시 기록이다. **13:31:17 KST 재개 관리기1426240을 시작했고, 13:31:25에 α=.5 FedOptima child1426248이 본학습을 시작했다.** 실제 GPU0 CUDA PID1829830과 데이터 방문 진행을 확인했다.

사용자가 GPU가 비었으므로 남은 실험을 실행하도록 지시했다. [11월11일 실행](../../11-11/01-distribution-comparison/README.md)의 완료된 α=.5 v6/82R와 SplitFedV2/64R는 재학습하지 않는다.

실행 순서는 **α=.5 FedOptima → IID NA-SFLv6 → IID SplitFedV2 → IID FedOptima**다. VGG5/cut2·100×500·B128/마지막116·seed42·Adam.001·FLOPs/FLOPS·±10% Mininet 설정과 원래 v6의 Proto+SD10%/W2를 유지한다. 최근 공식10평가 평균 strict>75%, 최고 정확도 strict 갱신 없는10평가 연속, 방법별36000초 중 먼저 충족하면 종료한다. FedOptima는50k 완료 local visit마다 비동기 관측한다.

학습 소스와 기존 worker/supervisor는 변경하지 않았다. 새 관리기만 `src/results/20261112_vgg5_100_distribution_resume_gpu0/run.py`에 추가했다. 기존 worker의 아직 존재하지 않는 결과 경로에만 새 학습을 실행하고, 이전 상태·비교그림·원시 결과는 보존한다. 복구 관리 상태와 갱신 비교표·그림은 새 결과 묶음에 저장한다. 기존 각 묶음의 `recovery_pointer.json`이 새 상태를 안내한다.

GPU0만 사용한다. 각 child 전 resident compute process가 있거나 메모리가 부족하면 즉시 중지한다. compute process 없이 사용률만 남으면 최대 두 번1초 간격으로 추가 조회하며, 기존의 사용률0%·80% 이상 가용 메모리 조건이 확인될 때만 시작한다. 실행 중 다른 작업이 끝나기를 기다리는 큐는 없다. 학습기 자체 GPU 검사도 유지한다.

완료 작업 제외·외부 프로세스/부족한 메모리 즉시 거절·일시 사용률 재확인의 모델 없는6개 검사가 통과했다. 기존 소스·관리·정식 소스 및 이전 보호 모델을 대조했고, 완료된 두 실행을 포함한542개 입력 파일을 SHA로 보존한다. 독립 검토에서 실행을 막는 문제는 없었다. 새 GPU 학습 Smoke나 기존 수치 검사는 반복하지 않는다.

- [현재 상태 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1404)
- [검증 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1405)
- [제어 검사 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1406)
- [보존 파일 SHA — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1407)

초기 실행 명령은 기존 컨테이너의 `/workspace/HSFL/src`에서 `python -u results/20261112_vgg5_100_distribution_resume_gpu0/run.py`다. 실행 관리기는 exclusive claim으로 중복 실행을 거절한다. 활성 관리기·입력·동결 소스는 수정하지 않는다.

각 native run은 표준4종 `accuracy_vs_round`, `accuracy_vs_time`, `representative_round_timeline`, `maximum_queue_snapshot` PNG/PDF와 manifest를 저장한다. 새 관리 묶음에는 조건별·전체 비교 CSV/JSON과 두 정확도 곡선을 저장한다. 정확도–시간은 초기 모델 배포부터 완료 평가까지 actual elapsed이며 FedAvg/평가를 포함한다. FedOptima는 실제 비동기 관측 window·sample buffer로 표시한다. 완료 여부는 새 status 및 completion_audit를 따른다.
