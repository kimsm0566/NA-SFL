# Trainer–Sender 2 in-flight Pipeline — C only

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


최초 작성일: 2026-11-05 (Asia/Seoul)

## 완료 확인 — 2026-11-06

**C 100round는11월5일20:21 KST에 정상 완료했다.** 마지막10평균68.522%(v5 68.633%),
최종67.55%/최고71.13%, 학습~평가10,081.117초로v5보다25분41초(13.26%) 줄었다.
같은 정의의FedAvg 포함 Fast/Slow/Server 모델 idle은74.97/74.90/65.62%다.
100round 자동감사와 이번source/artifact/실제최종5개모델hash 확인을 통과했고 프로세스는 종료됐다.
GPU0/B/추가학습·재평가·GPU회귀suite는 실행하지 않았다.
[정확도·idle·대기·통신·메모리·검증 전체 결과](../../11-06/01-pipeline-c-results/README.md)를 따른다.
아래17:41/16:53 학습·큐 상태는 당시 이력이다.

## 최신 상태 — 2026-11-05 17:41 KST

선행 SD-only는17:28 정상 완료했다. 큐PID303194가 완료감사/프로세스 종료/네트워크/원본 hash/
GPU1 idle을 검증하고 C 소스121개를 canonical에 반영했다. 실제2roundSmoke는480 Jobs/240 Client
Steps/480 Server Steps,60,000 visits·선택SD1220개를 처리했고 완료 감사를 통과했다.
240개 두 번째 Forward에서 첫 번째 UL과 실제 CUDA 이벤트의 보수적 중첩을 확인했으며 합계15.608client-seconds다.
graph/in-flight최대2, peak allocated10,759,894,528/reserved16,601,055,232bytes다. 2round로 장기안정성을 주장하지 않는다.
Smoke 자체 모델은 삭제했고 기존 registry는 보존했다.

**GPU1 fresh100round 본학습은17:32 시작해 진행 중**이다. 관리PID303194/학습PID308318이며
확인 시점4round 완료·error없음·source121개 불변이다. GPU0/B/추가 GPU suite는 실행하지 않았다.
[실시간 상태 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0974)와
[Smoke 완료 감사 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0975)를 우선한다.
아래16:53 대기 기록은 이력이며 C100round가 완료됐다는 뜻은 아니다. 활성Python/YAML은 변경하지 않는다.

## 현재 상태 — 2026-11-05 16:53 KST

**C 구현·CPU 검증·독립 검토를 완료하고 GPU1 지연 큐에 등록했다.**
큐 PID는 컨테이너 기준 `303194`이며 현재 `waiting_for_predecessor`다.
선행 SD-only 실험은 확인 시점 82/100round로 실행 중이고 C GPU 학습은 아직 시작하지 않았다.
원본 111개 파일은 그대로이며 검토 완료된 분리 사본 121개 파일도 동결했다.
이후 Python/YAML 수정은 선행 실험과 대기 중인 C의 hash 계약을 확인한 뒤 진행해야 한다.

- [실시간 지연 큐 상태 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0976)
- [CPU 최종 로그 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0977): **505 passed**, 기존 Matplotlib/Pyparsing 경고14개, 26.64초.
- [독립 검토 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0978): 미해결 finding 없음.
- [검토 완료 소스 hash — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0979), [변경 diff — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0980).
- [실행 준비 근거 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0981), [지연 반영 CPU 계약 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0982).

큐는 원본과 사본을 덮어쓰지 않고 대기한다. 선행 실험 정상 완료·100round 완료감사·
자식/관리 프로세스 종료·네트워크 정리·원본 hash 불변·GPU1 idle을 확인하면 검토한 변경분만 반영한다.
중복 실행은 exec 이후에도 유지되는 배타 잠금으로 막고, 검증한 메모리 바이트만 반영한다.
그 뒤 기존 단일 CLI로 실제 Mininet 2round Smoke→새 초기값 100round를 실행한다.
Smoke 검증 실패 시 100round를 시작하지 않는다. GPU0와 B는 실행하지 않는다.

이후 상태는 묶음의 `status.json`과 `smoke_test_audit.json`, `run_100round_audit.json`을 우선한다.
현재는 C 학습·Smoke·100round 완료를 뜻하지 않으며 100round 결과도 아직 없다.

사용자 첨부 명세의 **C=`w2_accum2`만 구현·실험**한다. B=`w1_accum2`는
코드·설정·Smoke·본학습을 만들지 않는다. A는 완료된 기존 v5 결과만 참조한다.
첨부의 A/B/C 전부 구현/비교 요구보다 사용자의 후속 제외 지시가 우선한다.

## 설계와 고정 조건

- v5 Prototype+Random SD10%/0.8SD+0.2Proto/MSEβ0.1/DualBN를 유지한다.
  현재 실행 중인 SD-only/CE1.0 조건을 Pipeline의 학습 모드로 사용하지 않는다.
- Fast8 전체 SD, Slow0·5는 전체배치Prototype+SD13개(B56은6개)를 한 HYBRID_JOB으로 전송한다.
- 같은 Client의 연속2batch Forward는 같은 파라미터로 수행한다. 각 Job은 별도 서버 FCFS
  F/B/Adam1회를 거치고, 두 입력 gradient를 각각1/2로 역전파한 뒤 Client Adam1회만 한다.
  마지막128/56도 batch동일가중이며, 홀수 batch의 마지막단일그룹은1/1이다.
- 24Jobs/Client/round·240ServerSteps/round, 12ClientSteps/Client/round다.
  Client F0.3/B0.6초 pacing과 Client 방문수FedAvg, 전원원본SD 평가를 유지한다.
- Trainer만 CUDA/autograd/Client optimizer를 소유한다. 기존 TCPRoundTransport의
  Client당단일UL Sender·독립DL Receiver를 재사용한다. Payload는 detached CPU 복제본이며
  그룹2개를 enqueue한 뒤 어떤 gradient든 ID로 소비한다. UL을2개로 병렬화하지 않는다.
- 미완료 Job/Graph/SendQueue/Completion은Client당최대2개다. B1 Gradient가 먼저 도착해도
  B2 Forward는같은파라미터에서끝내고,두Backward뒤에만Step한다. 실패시전체run을abort하며재전송재학습하지않는다.
- Server는 기존 PrototypeServer 공유1개를 그대로 사용한다. Full-payload수신완료순 FCFS,
  Job당1step, GlobalPrototype은drain/FedAvg뒤1회, DualBN평가는SD도메인이다.
- 기존 seed42/데이터/분할/GPU1 UUID/±10% rate trace를검증한다. GPU0는사용하지않는다.
  B가없으므로A와C차이는파이프라인+누적업데이트빈도의합성효과이며인과분리로표현하지않는다.

## 격리와 실행 순서

현재 SD-only100round가학습중이다. 원본111개는동결이며원본Python/YAML을변경하지않는다.
작업사본은 `src/results/20261105_trainer_sender_pipeline_c_seed42/working_source/`다.
이 위치는원본실행기의results prune대상이라원본snapshot/실행에영향을주지않는다.
분리사본은기존111개원본을해시검증해복제했으며새컨테이너/패키지를만들지않는다.

CPU계약검사·독립검토는분리사본에서수행한다. GPU1 C Smoke2round→fresh100round는
현재SD-only실험정상종료/완료감사·관리/학습프로세스종료·원본hash불변확인뒤진행한다.
원본반영도그종료조건이후에만한다. 결과·학습중모델을임의재개하지않는다.

## 구현 계획

> For agentic workers: use `superpowers:subagent-driven-development` for scoped tasks and independent review.

**Goal:** C만정확한2-graph/1-Client-step 파이프라인으로실행하고기존A와비교한다.
**Architecture:** 기존단일CLI/live_async/TCP/PrototypeServer를확장한다. 별도학습기를만들지않는다.
**Tech Stack:** 기존PyTorch/pytest/Mininet/Matplotlib;모든코드실행은기존hsfl-keepalive내부.
**Spec:** 첨부`7c5d48ea.../붙여넣은 텍스트.txt`와사용자B제외지시.

### Task 1 — Client graph/group owner

Create `utils/na_sfl_pipeline.py`, `tests/test_na_sfl_pipeline_client_cpu.py` (작업사본내).

`PipelineClient(client_id, model, config, prototype_mode=False)`의인터페이스:

- `begin_group(job_ids)`: 같은round/client의연속1~2개Job을예약하고zero_grad1회;
  version/parameter tensor `_version`을고정한다.
- `begin(job_id, images)`: 일반v5와같은반환값(job_id/client_version/activation/forward_cuda_s).
  미완료map에원본그래프를보존하며3번째Forward·중복ID·버전변경을거절한다.
- `prepare_upload(job_id, begun, labels)`: v5와같은SD_JOB/HYBRID_JOB dict;
  전용sample_indices를그대로쓰고전체배치Prototype을유지한다.
- `backward_job(job_id, gradient)`: tensor또는Hybriddict를검증한뒤group_size의역수로scaled
  backward만수행한다. optimizer.step하지않는다. returns job_id/version_before,
  backward_cuda_s, group_size, gradient_scale. 응답오류는파라미터/그래프를보존한다.
- `step_group()`: 모든Forward/Backward완료때만optimizer1회; version+1;
  returns version_before/version_after/optimizer_cuda_s/group_size.
- `pending`: 미완료그래프가있으면non-None, 완전히비면None.
  `pending_graph_count`, `pending_graph_bytes`, `max_pending_graphs`를 제공한다.
- `clear_pending()`: abort시전부정리하고zero_grad;부분그룹을정상완료로인정하지않는다.

RED→GREEN: Fast/Slow각고정Server의로컬평균Loss와gradient비교,128/56동일batch가중,
odd1개,gradient역순/중복/잘못된identity·shape/외부파라미터변경,24jobs12steps,graphbound2.

### Task 2 — Existing actor/TCP integration

Modify ONLY `utils/deit_async.py`, `utils/na_sfl_transport.py`; create engine/transport CPUtests.
기존W1 client_work는유지하고method `na_sfl_trainer_sender_pipeline`일때만C worker를선택한다.
새프레임프로토콜이나서버학습함수는만들지않는다.

위ClientAPI를사용해각group2forward→2submit→응답ID별backward→1step을수행한다.
기존Future registry를두Job에등록한다. 전송에막히지않고두번째Forward를진행하며
Future완료순으로소비할수있다. B1이먼저와도B2Forward를막지않는다.
같은Client의SD는기존단일SenderFIFO,DL은기존독립Receiver다.

Job row의기존필드/프로토콜필드는보존하고추가:
`pipeline_group_id`(integer, batch_index//2), `group_size`, `client_group_version`,
`client_optimizer_step_id`(step전version), `client_optimizer_step_performed`(그룹한row만true),
`client_backward_version`(backward시version), `client_version_after`(두row모두step후version),
`gradient_scale_to_group_mean`(1/group_size), `inflight_on_forward`, `pending_graph_count_after_backward`,
`pending_graph_bytes`, `sendqueue_enqueue_s`, `sender_dequeue_s`,
`gradient_available_s`, `client_idle_wait_s`(trainer가Future를기다린실제시간을중복없이그룹한row에),
`group_optimizer_step_start_s/end_s`, `group_complete_s`, `data_ready_s`,
`forward_compute_end_s`, `queue_depth_at_start`.

기존client phase padding은각F/B에유지한다. 마지막B의target에는그룹step실제시간을포함한다.
그룹두row에optimizer시간을중복계상하지않는다. completed_jobs는Job수240,
Client version증가는120/round다. Runtime boundary는기존drain과pendingmap을검사한다.
Transport추적은새mode row에한정하고CPU queuebyte/depth peak·Sender1개·완료2개bounded를기록한다.

RED→GREEN: 지연된 UL 중 B2 Forward 진입, 실제 CPU 소켓의 2 Job FIFO/전이중·응답 ID 역순,
중복·부분수신·abort/timeout, 새 필드 수식·기존 W1 회귀 보존.

### Task 3 — Metrics/reporting (독립 소비 계약)

Create `utils/na_sfl_pipeline_artifacts.py` and CPUtests only.
`write_pipeline_artifacts(run_dir, rounds, jobs, *, config, initial_evaluation=None, render=False)`
returns JSONable dict for run summary. 기존 결과 파일을 수정하지 않는다.

분모는 `training_wall_s_debug_only`다. 주 Server queue는
`server_start_s-sd_receive_complete_s`, 기존 내부 queue는 `dequeue_s-enqueue_s`로 별도 저장한다.
Server busy는 server_start/end 구간의 합집합이며, CUDA 모델 연산 시간과 구분한다.
Queue depth는 도착→서비스 구간의 적분/평균/최대를 저장한다.

동일 Client의 서로 다른 Job에서 모델 Forward CUDA 이벤트와 UL 구간
`[sd_send_start_s,sd_receive_complete_s]`의 교집합 합집합을 중첩 시간으로 측정한다.
CUDA 이벤트 시계를 host monotonic 시계에 정렬하고 정렬 오차를 뺀 보수적 하한도 저장한다.
입력 검사·복사·host scheduling을 포함한 Forward phase와 pacing 포함 시간은 보조 지표다.
Gradient pending elapsed와 Trainer의 실제 Future 대기 idle은 구분한다.
Round-end wait는 drain−마지막 group_complete, Sender queue wait는 dequeue−enqueue다.
그룹 Step은 한 번만 계상하고 bytes/window/peaks/Job·Client·round 이벤트를 CSV/JSONL로 저장한다.
Graph bytes는 boundary tensor 보유량 하한이며 autograd 전체 메모리가 아니다.
render=True일 때 정확도/시간/queue·idle/overlap timeline PNG/PDF를 만든다.

RED→GREEN: interval union/중복 방지, queue-depth 적분, partial/odd group, 0 overlap,
Client 120 Step·Server 240 Step, 실제 GPU utilization과 구분한 idle, 미측정 null.

### Task 4 — Config/trainer/launch and verification (root)

- 새 method `na_sfl_trainer_sender_pipeline`을 PROTO_METHODS/NO_AUX_METHODS에 추가한다.
  새 pipeline config는 C(max_inflight2/accum2)로 고정하고 B 설정을 거절한다.
- Trainer는 PipelineClient/기존 PrototypeServer를 선택한다. Client version/Step 검사와 checkpoint
  경계를 2 Job당 1 Step으로 확장하고 기존 mode 검사는 유지한다.
- 실제 v5 기준 설정·초기값/분할/links/GPU UUID/240 Job 입력을 비교한다.
  CLI `--pipeline-experiment --baseline-reference`로 C 2round Smoke→fresh100round를 실행한다.
- CPU 전체 회귀·독립 review, 원본 frozen hash·checkpoint registry를 보존한다.
- 실제 Smoke에서 GPU1 overlap>0, graph/window2, Client당24 Jobs/12 Steps,
  Server240 Steps/round, Hybrid48 Jobs/선택SD610개/round, DualBN240/240,
  prototype 1회/round, 실제 TCP bytes·drain·finite·자체 Smoke 모델 삭제를 검증한다.
- Main 이후 A와 정확도/last10/TTA/시간/Queue/Idle/Overlap/Memory/bytes/Step 수를 자동 비교한다.
  B가 없어 두 효과를 인과 분리할 수 없음을 기록하고 최종1개/전체최신5개를 관리한다.

## Rulings / ledger

- 기존 Git 이력이 없어 원본 hash를 기록한 분리 copy를 사용한다.
- 사용자의 C 구현·실험 지시가 실행 범위이며 B를 다시 제안하지 않는다.
- CPU는 소형 합성 계약 검사만 사용하고 실제 ResNet/CIFAR 학습·추론은 GPU로 실행한다.
- 현황: 분리 copy 111개로 시작해 10개 파일을 추가하고 기존8개를 수정했다. 원본111개는 불변이며,
  최종 사본121개를 hash로 동결했다. C GPU 실행은 선행 실험을 기다리고 있다.

## 실행·검증 명령과 산출물

모든 Python 명령은 기존 `hsfl-keepalive` 컨테이너 안에서 실행한다.
큐는 이미 등록되어 있으므로 아래 학습 명령을 중복 실행하지 않는다.
GPU1은 UUID로만 노출하며 논리 device0을 사용한다.

```bash
cd /workspace/HSFL/src
CUDA_VISIBLE_DEVICES=GPU-029a0a4c-92bf-adf8-8c9f-2b082a20dd50 \
PYTHONDONTWRITEBYTECODE=1 python -u run_exp_main.py \
  --config configs/na_sfl_pipeline_c.yaml --pipeline-experiment --device 0 \
  --baseline-reference /workspace/HSFL/src/results/20261104_proto_random_sd10_seed42/run_100round/na_na_sfl_proto_random_sd_seed42_k0_72a25ec6ea_20261104T071147Z_6d3d1e35
```

현재 canonical에는 큐가 검증 후 반영한 C 소스가 있으며 본학습이 사용 중이다.
분리 사본 최종 CPU 검증은 다음과 같이 수행했다.

```bash
cd /workspace/HSFL/src/results/20261105_trainer_sender_pipeline_c_seed42/working_source
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH=$PWD:/workspace/HSFL/src/reference_external/FedOptima/.hsfl_deps \
python -m pytest -q -p no:cacheprovider tests/*cpu.py
```

실제 v5의 원시 config와 C YAML/CLI를 대조해 method/pipeline/output/device 이외의 설정이
동일함을 확인했다. 작은 CPU 모델·소켓 계약 검사는 CUDA 학습 성공을 의미하지 않는다.
실제 GPU에서는 model Forward 이벤트의 보수적 UL 중첩 하한>0, 240 Jobs/120 Client Steps,
240 Server Steps/round, 입력·sample identity, BN/Prototype·실제 TCP bytes·drain·checkpoint를 검증한다.
Smoke 자체 모델은 finite/hash 검증 후 삭제하며 기존 registry는 보존한다.

완료 후 결과 묶음에 `comparison.csv/json`, `communication_bytes.csv`, 정확도 round/time,
queue/busy/idle와 overlap/memory/steps PNG/PDF를 자동 저장한다. 각 run의
`pipeline_events_by_job.csv`, `pipeline_events_by_client.csv`, `pipeline_rounds.csv`,
`pipeline_summary.json`에 이벤트와 지표를 보존한다. Test는 전원 원본 SD다.

기존 `per_job.jsonl`은 원시 엔진 record에 보고용 alias를 더하므로 원시 trace hash를
그 JSON에서 재계산하지 않는다. 기록된 digest는 manifest로 보존하고 원시 Server batch trace,
FCFS/version/group/input/bytes/drain은 독립 검사한다. 새 C 묶음의 `supervisor.console.log`는
CLI 반환 후에도 경로 한 줄이 추가되는 열린 파일이므로 manifest의 `excluded_artifacts`에 명시한다.
실험 원시 산출물과 source snapshot은 hash 검증한다. 기존 선행 로그는 마지막 정확한 경로 출력과
그 이전 prefix hash까지 확인하며 원래 파일을 고치지 않는다.
