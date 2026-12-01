# VGG5·100 Client target75: 본학습 실패와 부분 결과

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


**세 방법 비교는 완료되지 않았다.** NA-SFLv6가21round를 완료한 뒤22round의 Client Forward에서 CUDA OutOfMemoryError로 중단됐다. 상위 관리자는11월9일00:59:39 KST에 `failed`로 종료했으며, 뒤의 SplitFedV2와 FedOptima 본학습은 시작하지 않았다. 짧은 Smoke 결과를 본학습 결과로 대체하지 않는다.

| 방법 | 본학습 상태 | 마지막/최고 정확도 | 최근10R 평균 | 마지막 완료 평가까지 시간 |
| --- | --- | ---: | ---: | ---: |
| NA-SFLv6 | 21R 완료,22R OOM | 53.41% /53.41%(R21) | 49.776% | 799.762초(13분19.762초) |
| SplitFedV2 | 미시작 | — | — | — |
| FedOptima | 미시작 | — | — | — |

v6의75% 목표는 미달했다. **10시간 예산에 도달해서 종료한 것이 아니라 오류로 종료했다.** 완료21R 학습구간 합계540.348초/평균25.731초, 기록된 round 시간은 평균31.321초다. 누적799.762초는 초기 모델 배포부터R21평가 완료까지이며 모델 전송/FedAvg/평가/라운드 사이 기록 작업을 포함한다. 실패한R22 tail·최종 예외/정리 시간은 이 누적 평가 시각에 포함하지 않는다.21R까지 local1,050,000visits/Server8,400Steps/Client4,200Steps를 확인했다.

## 오류와 메모리

후속11월10일 진단에서 **매회 바뀌는 연산 worker/stream 조합의 cuBLAS workspace 누적**을 같은 동결 소스10명 CUDA 실행으로 재현했다. 고정 worker+stream은6회 내내 allocated183.378MiB, 원래 방식은776.503MiB로 증가했다. cuDNN 비활성화 설정도 확인했다. [원인 분석과 범위](../02-vgg5-memory-root-cause/README.md)를 따른다. 아래 원인 미확인은 최초 결과조회 당시 상태이며, 실패한100명 프로세스의 정확한 allocation 구성은 소급 측정하지 않았다.

OOM 메시지는16MiB 추가 할당 실패, GPU 프로세스 사용23.57GiB, PyTorch allocated13.35GiB·reserved 중 미할당9.24GiB를 보고한다. 완료 round의 peak allocated는R1약2.29GiB→R21약13.49GiB로, peak reserved는약9.04GiB→22.61GiB로 증가했다. 예약량과 실제 할당량이 모두 증가했으므로 단순히 여유 캐시만 많았다고 설명하지 않는다. 정확한 객체 보존/stream별 재사용 기여도는 아직 측정하지 않았다.

2round 검증 통과는 장기 안정성을 입증하지 못했다. 최초 OOM 뒤 실패 checkpoint 정리 코드가 분리 사본의 출력 경로를 허용하지 않아 `ValueError: failed checkpoint lies outside allowed results`도 발생했다. 그 때문에 native run의 `status.json`은 `running`으로 남았지만, **상위 status의 `failed`와 실제 오류 로그가 우선**이다. 현재 GPU 조회는 GPU0 78MiB/0%, GPU1 6MiB/0%로 해당 학습은 실행 중이지 않았다.

기존7개 모델·registry 해시와 실행 source649/관리11입력 해시를 확인했다. 원래 실패 로그/지표/상태/소스는 수정하지 않았다. 이 작업의 `checkpoints/final.pt`도 남아 있으며 해시를 기록했다. 모델을 새로 읽어 평가하거나 학습하지 않았으므로 재개 가능성/유한성 검증을 추가로 주장하지 않는다. 이번 보고에서는 새 학습/재시작/코드 복구를 실행하지 않았다.

## 원시 결과와 재현

- [집계 JSON — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1306)
- [세 방법 상태 CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1307)
- [원시 완료 round CSV 사본 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1308)
- [입력/출력 해시와 보존 감사 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1309)
- [실패한 원래 상위 상태 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1310)
- [원래 v6 오류 로그 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1311)

새 보고서는 기존 컨테이너에서 CPU 원시기록 집계·plot만 수행한다. CUDA를 사용하지 않는다.

```bash
docker exec -w /workspace/HSFL/src -e CUDA_VISIBLE_DEVICES= \
  -e PYTHONDONTWRITEBYTECODE=1 hsfl-keepalive python \
  results/20261110_vgg5_100_target75_status/report_partial.py
```

## 실패 표시가 있는 표준 네 그래프

모든 그림은 **R1~21의 완료 기록만** 사용한다. 실패한R22 tail의 전체 큐는 측정되지 않았으므로 전체 실행 최대 큐라고 주장하지 않는다. 제목과 `four_plot_manifest.json`에 실패/완료 round 범위 및 미측정 tail을 명시했다. 수신완료→서비스 대기가 primary이며 내부 enqueue→dequeue와 구분했다. 대표 round는 완료 round의 학습시간 중앙값에 가장 가까운 실제 round다. 정확도–시간의 범위는 위799.762초까지다.

1. [라운드–정확도 PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1312) / [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1313)
2. [시간–정확도 PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1314) / [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1315)
3. [대표 round 타임라인 PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1316) / [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1317)
4. [완료 round 내 최대 Queue PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1318) / [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1319)

추가 그림: [라운드별 메모리 PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1320) / [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1321).
