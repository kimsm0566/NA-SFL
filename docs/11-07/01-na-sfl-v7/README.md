# NA-SFLv7 구현 준비

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


작성일: **2026-11-07 (Asia/Seoul)**.

사용자 요청: GPU0 네 방법 비교 실험을 계속 실행하면서 첨부 v7을 구현한다. 현재 상태는 **분리 소스 사본 구현 및 모델 없는 제어·전송·집계 검증 완료, 실제 CUDA/Mininet 기능 확인과 Probe는 대기**다. v7 학습·5round Probe·λ 후보 학습·100round·MSE ablation은 실행하거나 큐에 등록하지 않았다. GPU1도 사용하지 않았다.

## 소스와 보존

- [구현 사본 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1061), [사용자 명세 원문 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1062), [계획과 결정](PLAN.md).
- 기존 Git checkout이 없어 검증한166개 소스를 복제하고 SHA256 map으로 추적했다. 활성 `src/`의 Python/YAML은 수정하지 않았다. 현재 네 방법 supervisor는 원래 소스 그대로 실행한다.
- 사본의 `results -> ../..` 링크는 프로젝트 공용 결과·checkpoint 대장을 사용하기 위한 것이다. 데이터 경로는 절대 `/workspace/HSFL/src/datasets`다. 모델·데이터는 복사하지 않았다. 사본의 source snapshot walker는 `results` 링크를 순회하지 않는다.
- 원래 `PipelineClient`와 `PrototypeServer` 파일은 그대로다. 신규 `na_sfl_v7_contrastive` method에서만 `ContrastivePipelineClient`를 선택한다. 기존 v5/v5.5/v6 및 SD100% 비교 method는 유지한다.

## 구현한 학습 경로

**v7의 기준은 원래 v6인 Prototype+Random SD10%**다. 현재 네 방법 비교의 Proto 제거·SD100%/FLOPs 조건과 구분한다. v7 설정은 기존 v6의 Client F.3/B.6초·±10% Mininet을 유지하며, 새 FLOPs 조건으로 임의 전환하지 않았다.

서버의 0.8 SD +0.2(ProtoCE +β MSE), β.1, count 가중 CE/MSE, Dual BN, FCFS 및 Job당 Adam1회는 바꾸지 않았다. Fast 전체 SD와 Slow 전체배치 Prototype 각각을 한 번씩 count 가중 집계하며 Slow의 추가 SD13개를 다시 집계하지 않는다. 현재 Shared Server의 기존 코드가 이 동작을 이미 수행한다.

Round1은 Anchor/Local gradient를 사용하지 않는다. Round2부터 이전 완료 라운드의 고정 memory snapshot을 GAP→L2 normalize한 FP32 Anchor로 바꾼다. 클래스·count·version도 함께 보내며 이전 라운드 count0/zero-norm 클래스는 제외한다. 서버 MSE 메모리의 기존 missing-class 보존 정책은 변경하지 않는다.

Anchor는 실제 Mininet DL의 tensor frame으로 Client마다 전달한다. 메타데이터의 `kind=anchor`, `tag=roundN_anchors`로 모델 전송과 구분한다. 10클래스×128차원이면 float5120bytes +class80 +count80 +version8 = **5288payload bytes/Client/round**이며 JSON header·TCP/IP overhead는 별도다. 전송 및 변환 wall은 학습 wall/TTA에 포함된다.

Trainer는 두 Forward/Payload 제출 후 **같은 Forward 그래프**로 전체배치 Local Contrastive Loss를 계산한다. `autograd.grad(..., retain_graph=True)`로 Client 파라미터 gradient만 따로 보관하며 `.grad`·파라미터·Optimizer를 변경하지 않는다. 이미 도착한 서버 응답은 기존 Future/Completion Queue에 남는다. 두 서버 gradient가 기존 규칙대로 backward된 후, 그룹 평균 local gradient를 λ만큼 더해 Client Adam을 한 번 수행한다. Singleton 그룹은1로 나눈다. 추가 Forward·Server Step·Client Step은 없다.

Fast/Slow 모두 전송 여부와 관계없이 전체배치 샘플이 Local Loss에 참여한다. Positive Anchor 없는 샘플은 제외하고 유효 샘플 평균을 사용한다. Anchor2개 미만/유효 positive 없음은 사유와 함께 skip한다. Anchor는 detach하며 local 연산은 FP32다. Probe에서는 같은 gradient를 계산하지만 업데이트에는 절대 더하지 않는다.

## 변경 파일

모두 위 분리 사본 안의 경로다.

| 파일 | 역할 |
|---|---|
| `utils/na_sfl_contrastive.py` | Anchor/Proxy Loss, Client gradient 분리·결합, norm/cosine, buffer 해제 |
| `utils/na_sfl_contrastive_reports.py` | 그룹/Job Loss 분리, Probe 통계·λ 후보, 중첩·idle 집계 |
| `utils/na_sfl_v7_stages.py` | 완료 Probe→후보 config, 짧은 실험 선택 보고, fresh100round config 생성; 학습 실행 없음 |
| `utils/na_sfl_config.py`, `utils/option.py` | v7 opt-in 및 입력 검증 |
| `utils/na_sfl_train.py` | v7 Client 선택, 라운드 Anchor 배포, 원시 지표 저장 |
| `utils/deit_async.py` | 두 제출 뒤 Local callback, 응답 소비 전 연산, CUDA/host 이벤트 |
| `utils/na_sfl_network.py` | 기존 tensor 전송의 Anchor frame kind·실제 bytes 구분 |
| `utils/na_sfl_run.py`, `run_exp_main.py` | 환경/요약 기록, `v7-report` 진입점 |
| `configs/na_sfl_v7_probe.yaml`, `na_sfl_v7_smoke.yaml` | λ 미정 Probe/2round 기능 확인 설정 |
| `tests/test_na_sfl_v7_control.py`, `test_na_sfl_v7_cuda.py` | 모델 없는 검사 및 작성된 CUDA 수치 계약 |

## 지표와 λ 결정

`gradient_probe.csv`/`contrastive_groups.json`에는 동일 그룹·Client parameter version의 G_server/G_con, cosine, 첫 convolution/마지막 convolution gradient norm, Local Loss, 실제 적용 여부를 기록한다. 그룹 평균으로 정규화한 뒤 norm을 측정한다. 서버의 개별 Loss gradient 분해는 선택 항목이므로 추가하지 않았다.

`contrastive_losses.csv/json`에는 SD/Proto/MSE의 원본과0.8/0.2/0.2β 가중값을 Job별로 저장한다. `contrastive_summary.json`은 Fast/Slow/round별 mean/population std/median/min/max, cosine 음수 비율, 후보별 gradient ratio·weighted Local Loss를 저장한다. λ는 유효한 양의 norm pair만 사용해 **.2×median(G_server/(G_con+1e-12))**로 후보를 만든다. 지금은 실제 Probe가 없어 λ를 정하지 않았다.

실제 완료5round Probe의 그룹 중복/누락·round/version·R1 skip·finite norm·비적용을 검사한다. 단계 입력은 sealed manifest hash와 대조한다. 짧은 학습은 같은 초기값/데이터/소스/GPU/설정/temperature·실제 링크 속도표를 검사하며 Probe와는 공통5round 속도 prefix를 비교한다. Horizon별 전체 속도표 hash를 같다고 요구하지 않는다.

기본 짧은 실험은 각10round, λ0/0.5x/1x/2x다. 마지막5평균 우선→wall→낮은λ 순 선택은 초기 선별 기준이며 최적성/통계적 유의성을 주장하지 않는다. 결과를 확인한 뒤 main config를 생성한다. λ0가 선택되면 양의 λ가 확인되지 않았으므로 main 생성은 중단한다. Probe checkpoint를 이어 쓰지 않으며 모든 후보/main은 fresh다.

Local 중첩은 host 구간과 clock-aligned CUDA Event 구간·정렬 오차를 줄인 하한을 나눠 기록한다. Upload 합집합과 응답 대기 구간을 교차시킨다. `post_all_responses_tail_s`는 모든 응답 도착 이후 남은 **관측 Local 구간**이며 기존 실행 대비 추가 round 시간으로 해석하지 않는다. Counterfactual 추가 시간은 null이며 동일 조건 baseline이 필요하다.

`contrastive_system.json`과 Client/Server idle CSV는 paced F/B 및 Local host phase의 합집합을 사용한다. FedAvg 전체 시간은 한 번만 더한 별도 분모를 제공한다. Server는 서비스 wall 기준이며 모델 CUDA 시간/큐 수치는 기존 pipeline artifact에 별도로 남는다. 평가/물리 GPU utilization과 구분한다.

## 검증 결과와 남은 범위

- 제어/설정/실제 socket tensor framing/보고 검사31개와 영향 범위 기존 검사를 합쳐 **119개 통과**, 기존 Matplotlib/PyParsing deprecation warning14개다. [최종 검증 로그 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1063).
- [구문·import·CLI 설정 검사 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1064): Python160개, import8개, Probe/Smoke 설정2개, CUDA 초기화 없음.
- CUDA 수치 계약29개는 **수집만 확인하고 실행하지 않았다**. R1/R2, Fast/Slow, Probe/λ0/λ>0, 두 배치/Singleton, reference Adam update, missing Anchor, abort 해제를 다룬다. CPU 모델 연산으로 대신하지 않았다.
- 독립 검토에서 Local tail 과대계산과 입력 순서에 따른 temperature 누락, Probe provenance 검사를 지적받아 실패 재현 후 수정했다. 최종 검토에서 미해결 P1/P2는 발견되지 않았다.
- GPU0가 사용 중이므로 실제 Mininet2round 기능 실행·CUDA graph/gradient 수치·메모리·중첩은 아직 미검증이다. GPU 회귀 suite는 실행하지 않았다. 실제 수렴/정확도/TTA 개선을 주장하지 않는다.

## 후속 실행 명령 — 현재 실행하지 않음

**GPU0의 네 방법 실험이 모두 끝난 뒤**, 동일 keepalive 컨테이너의 사본에서 실행한다. 기존 busy/free80% GPU guard는 그대로다. GPU1은 지정하지 않는다.

```bash
# 실제2round 기능 확인: 자체 checkpoint 검증·폐기, 기존 대장 보존
docker exec -w /workspace/HSFL/src/results/20261107_na_sfl_v7_preparation/working_source \
  -e CUDA_VISIBLE_DEVICES=GPU-7d535c37-129f-638e-71e0-06eeae4751f5 \
  -e OMP_NUM_THREADS=2 -e NA_SFL_CONTAINER_NAME=hsfl-keepalive hsfl-keepalive \
  python -u run_exp_main.py --config configs/na_sfl_v7_smoke.yaml

# 기능 검증 후 별도 fresh5round diagnostic Probe
docker exec -w /workspace/HSFL/src/results/20261107_na_sfl_v7_preparation/working_source \
  -e CUDA_VISIBLE_DEVICES=GPU-7d535c37-129f-638e-71e0-06eeae4751f5 \
  -e OMP_NUM_THREADS=2 -e NA_SFL_CONTAINER_NAME=hsfl-keepalive hsfl-keepalive \
  python -u run_exp_main.py --config configs/na_sfl_v7_probe.yaml

# 이후 모델 연산 없는 후보 생성; PROBE_RUN은 위 Probe의 고유 native run 폴더
python run_exp_main.py v7-report candidates --probe PROBE_RUN --output CANDIDATE_DIR
# 생성된00..03 YAML을 각각 단일 GPU0에서 fresh 실행한 뒤
python run_exp_main.py v7-report select --runs BASE_RUN LOW_RUN MID_RUN HIGH_RUN \
  --candidate-decision CANDIDATE_DIR/candidate_decision.json --output SELECTION.json
python run_exp_main.py v7-report main-configs --selection SELECTION.json --output MAIN_CONFIG_DIR
```

후처리 `python` 명령도 반드시 기존 컨테이너·같은 작업 디렉터리에서 실행한다. 생성기는 학습을 실행하거나 예약하지 않는다. β0 ablation은 v7 `prototype.alignment_weight_beta: 0`으로만 설정하며 Anchor/집계는 유지한다. 기본 첫 실험은 β.1이다.
