# NA-SFLv3 조건부 Loss / BN 실험

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


사용자 [명세](spec.txt)에 따른 **세 조건 모두 GPU1에서 각각100round를 정상 완료했다.** 2026-11-04 02:25:13~12:06:50 KST, 준비·저장까지 포함한 전체 실행은 **9시간41분37초**다. [완료 상태 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0878), [완료 감사 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0879).

## 최종 결과와 자동 분기

| 조건 | Fast SD:Proto | 최종 Test | 최고 Test | 마지막10round 평균 | 학습~평가 누적 wall |
|---|---|---|---|---|---|
| 기존 v3·공통 BN | 0.5:0.5 | 57.46% | 62.83% | 57.540% | 3시간15분45초 |
| Loss 변경·공통 BN | 0.8:0.2 | 57.06% | 65.76% | 62.220% | 3시간13분28초 |
| Proto BN Freeze | 0.8:0.2 | 37.22% | 45.05% | 37.246% | 3시간13분24초 |
| Dual BN | 0.8:0.2 | 60.44% | 66.70% | 62.453% | 3시간13분10초 |

Stage A의91~100round 원시 평균 **62.22 > 57.54**이므로 개선으로 판정하고 Freeze·Dual 모두 **0.8:0.2**로 실행했다. 결정 시각은05:39:13 KST이며 두 BN 조건을 시작하기 전에 [decision.json — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0880)에 원시10개씩·정확한 평균·입력 hash를 저장했다. 분기에는 반올림, 최고/최종 정확도, 시간을 사용하지 않았다.

Loss 변경은 기존 v3보다 마지막10round 평균이 **+4.680%p**였다. Dual은 기존 v3보다+4.913%p지만 **동일0.8:0.2 공통 BN보다+0.233%p**다. Freeze는 동일 Loss 공통 BN보다−24.974%p로 낮았다. 따라서 이번 단일 seed에서는 Loss 비중 변경의 개선이 관측됐고, 통계 분리만의 뚜렷한 추가 효과는 확인하지 못했다. 공유 BN이 주된 원인이라는 가설을 지지하는 결과로 해석하지 않는다. live FCFS 도착 순서도 실행마다 달라질 수 있어 통계적 우열이나 원인별 기여도를 확정하지 않는다. 모든 조건은70%에 미도달했다.

[100round 정확도 곡선 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0881)

[시간 기준 곡선 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0882), [비교 CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0883), [전체 요약 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0884).

## 고정한 순서와 판단

1. `v3_loss_08_02_shared_bn`: Fast SD0.8/Proto0.2·공통 BN,100round.
2. A의91~100round Test 정확도10개 평균을 기존 v3 원시 평균 **57.54%**와 엄격한 `>`로 비교한다. 동점은 개선 아님이다. 최고/최종 정확도·시간을 분기에 사용하지 않는다.
3. 개선이면 Freeze와 Dual을 모두0.8/0.2, 아니면 모두0.5/0.5로 각각 새 초기값에서100round 실행한다. Freeze→Dual 순차 실행이며 A 실패/NaN/누락/조건 불일치는 분기하지 않고 중단한다.

판정은 Decimal로 기록된 정확도를 평균해 비교하고 수치·Boolean·원시10개·원본 지표 hash를 `decision.json`에 남긴다. 두 BN 조건의 같은 Loss 공통 BN 기준은 개선 시 A, 개선이 아니면 기존 v3다. 원본 v3 대비 변화와 같은 Loss 기준선 대비 변화를 구분해 비교표에 기록한다. 단일 seed의 분기는 통계적 우월성 검정이 아니다.

## 재사용한 기준선·환경

기존 `20261103_na_sfl_v3_v4_gpu1/v3/na_na_sfl_v3_proto_seed42_k0_b15ae4acdc_20261103T060459Z_a49d761a`의100round 원시 결과를 기준선으로 사용한다. 최종57.46%, 최고62.83%,91~100평균57.54%다. 원본 summary/config/environment/partition/round_metrics와 동결 source의 manifest hash를 확인하고 실행 중에도 주요 원본 hash를 재확인한다.

- Quadro RTX5000 물리 GPU1 UUID `GPU-029a0a4c-92bf-adf8-8c9f-2b082a20dd50`만 노출하고 내부 device0으로 실행한다. GPU0은 배정하지 않는다.
- 기존 `hsfl-keepalive` 컨테이너를 재사용한다. 새 컨테이너나 전역 네트워크 변경은 없다.
- CIFAR10/CIFAR-stem ResNet18/cut2,10×3000장, Dirichlet α0.1, seed42, B128·마지막56, Adam0.001·wd0.0005.
- Fast8명 SD·Slow0/5 Prototype, Shared Server individual FCFS, Aux/Concat/Pseudo 없음. Global Prototype/count 가중 CE·MSE/beta0.1·Client FedAvg/reset·Server optimizer 지속을 유지한다.
- Client F0.3/B+Adam0.6초, Fast100/100·Slow20/50Mbps, RTT10ms, 독립 UL/DL round별±10%, rate_seed42. 기존 속도표 hash `7c036779efc07c6b7fe1dad1de1437da1d4130a1994d20558cff2267b8dee414`와 일치해야 한다.
- 각 완료 조건의 초기 Client/Server/Aux hash·분할/data hash·GPU UUID·network trace·source를 교차 확인한 뒤에만 다음 조건을 진행한다. 같은 seed에서도 live FCFS 순서는 달라질 수 있다.

## 구현과 BN 의미

| 파일 | 내용 |
|---|---|
| `utils/na_sfl_bn.py` | Server 전용 BN 정책 controller, 모드·버퍼 참조 복원, 공유 affine, 양 domain checkpoint·counter 검증 |
| `utils/na_sfl_bn_experiments.py` | 기존 CLI의100round 조건 dispatch, 원본 검증·엄격 분기·실패/취소 정리·통합 표/그래프·보관 감사 |
| `na_sfl_prototype.py` | 각 forward의 BN domain 지정, 한 Job 한 backward/step 유지, loss/BN 진단과 extra state 연결 |
| `na_sfl_config.py`, `option.py` | `bn_policy`, Fast loss CLI, `--v3-bn-ablation`, `--baseline-reference`. 기본 shared0.5/0.5 보존·새 BN 정책은 v3만 허용 |
| `na_sfl_train.py`, `na_sfl_run.py` | SD 평가 domain 확인, round별 BN 통계 JSONL·checkpoint 경계 교차검사·환경/요약 |
| 신규 CPU 검사2개 | BN 통계·gradient·저장/복원·공유 동작 동일성, 분기 정밀도/실패/순서/취소 |

Freeze는 Proto forward의 BN `training` flag만 false로 바꾸고 처리 후 복원한다. 전체 model eval이나 no_grad는 사용하지 않는다. SD보다 Proto가 먼저 도착하면 초기0/1통계를 사용하며 `bn_proto_before_first_sd`로 기록한다.

Dual은 기존 model의 mean/var/counter를 SD용으로 유지하고 controller에 Proto용 버퍼만 둔다. Proto forward 동안 참조를 교체하고 반드시 복원하며 Conv/Linear/BN affine과 optimizer state는 동일 Tensor를 공유한다. 추가 Proto 통계는 checkpoint의 `server_extra_state.batchnorm`에 저장하고 SD 통계는 원래 model buffer 및 extra state에 포함한다. 복원 시 두 SD 사본의 일치, 양 domain counter와 실제 Job 이력을 검사한다. 초기 모델 state key/RNG가 바뀌지 않아 기준선 초기 hash를 유지한다.

각 Job에 `L_SD/L_ProtoCE/L_Align/L_proto/L_fast_weighted`, BN forward/update 수와 초기 Proto 여부를 기록한다. `bn_statistics.jsonl`은 각 round의 모든 BN mean/var/counter를 domain별 보관한다. 실제 SD evaluation에는 기본 모델의 SD buffer를 사용한다(shared 정책의 평가 통계는 기존 mixed shared).

## 검증 결과

전체 CPU **226개 통과**, 기존 Matplotlib/pyparsing 경고14개. [실제 최종 로그 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0885). 작은 합성 모델의 Freeze/Dual/shared 연결·공유 affine·combined backward/Adam1step·SD 출력/optimizer/두 domain round-trip Smoke를 포함한다. 실제 ResNet 모델의 CPU 학습/평가가 아니다. GPU 회귀 suite와 별도 GPU Smoke 학습은 실행하지 않았고 요청된 Stage A 본 학습부터 GPU를 사용한다.

독립 코드 검토에서 취소 시 자식 프로세스 유실과 BN checkpoint 정합성 누락2건을 발견했다. 재현 검사 RED→GREEN으로 SIGTERM→SIGINT 정리/종료 대기 및 필요 시 소유 process group 종료, 실제 BN tensor counter·committed Job history·중복 SD buffer 검증을 추가했다. 검토자가 수정 후33개 집중 검사를 통과하고 추가 중요 문제 없음을 확인했다. 전체226개·CLI 검사를 다시 통과한 뒤 소스를 동결했다.

공통 BN에서 고정 입력/순서의 SD→Proto forward/backward·Adam trace가 수정 전과 bitwise 같음을 합성 모델로 확인했다. 학습 중 활성 Python/YAML은 변경하지 않았다. 완료 후 CPU 감사에서 각100round의 연속성·정확도 평균·각300만 visits/Client와Server 각24,000updates·기준선과 초기값/데이터/분할/네트워크/seed/GPU UUID 일치 및 산출물/source hash를 대조했다. BN10개 layer는 공통43,200회, Freeze SD19,200회·Proto0회, Dual SD19,200회·Proto24,000회의 통계 갱신을 확인했다. 네트워크는 모두 closed·cleanup error0이며 학습 프로세스가 남지 않았다. 새 GPU 실행이나 회귀 검사는 추가하지 않았다.

## 실행과 산출물

```bash
docker exec -d -w /workspace/HSFL/src \
  -e CUDA_VISIBLE_DEVICES=GPU-029a0a4c-92bf-adf8-8c9f-2b082a20dd50 \
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID -e NA_SFL_CONTAINER_NAME=hsfl-keepalive \
  -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 \
  -e MPLBACKEND=Agg hsfl-keepalive sh -c \
  'exec python -u run_exp_main.py \
   --config results/20261104_v3_bn_loss_conditional_seed42/inputs/suite.yaml \
   --v3-bn-ablation \
   --baseline-reference results/20261103_na_sfl_v3_v4_gpu1/v3/na_na_sfl_v3_proto_seed42_k0_b15ae4acdc_20261103T060459Z_a49d761a \
   > results/20261104_v3_bn_loss_conditional_seed42/suite.console.log 2>&1'
```

위 명령은 완료한 실행 기록이며 같은 결과 경로에서 중복 실행하지 않는다. 동일 실험을 새로 실행하려면 날짜 우선 규칙의 새 결과 경로를 사용한다. 오류는 status/exception.log에 남기고 후속 조건을 시작하지 않는 동작을 유지한다.

결과 묶음은 [전용 폴더 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0886)다.

- 준비: `preflight.json`, `source_changes.json`, `verification.json`, `baseline_reference.json`, `source_snapshot/`, `source_sha256.json`, `network_rate_scenario.json`.
- 실행: `status.json`, `suite.console.log`, 각 조건의 `*_launch.json` 및 console log, `inputs/`.
- 각 조건: `stage_a_loss_08_02/`, `stage_b_bn_freeze_proto/`, `stage_b_bn_dual/` 아래 고유 run의100round 지표·loss·시간·BN 통계·정확도 곡선·최종 모델·manifest.
- A 완료 후: `decision.json`, 당시까지의 `comparison.csv/json`, `accuracy_by_round.png`, `accuracy_by_elapsed.png`, `README.md`를 생성하고 각 BN 조건 완료 후 갱신한다.
- 전체 완료 후: `summary.json`과 최종 비교표를 남긴다. `tta70`은 최초 평가 crossing이며 미도달은 null/N/A다.

기존 원시 결과·config·source snapshot은 보존한다. 새 실험별 최종 checkpoint1개·프로젝트 최신5개 정책을 유지하고 각 완료마다 실제 파일/hash와 [보관 문서](../../10-24/01-storage-policy/README.md)를 갱신한다. 현재 기준선 v3 모델은 새 세 조건 완료 후에도 최신5개에 포함된다. 과거 정책으로 이미 정리한 모델을 복구하거나 다운로드하지 않는다.

[계획·검토 초점](PLAN.md).

## Stage A 첫 실제 라운드 확인

첫 round30000장·Client/Server 각240updates, SD192/Proto240forward,10개 Server BN counter각432를 확인했다. Test17.05%, 초기 배포부터 평가까지119.651초였다. 기준선 첫 round의240개 Job별 입력 hash·sample ID·label·Prototype count가 모두 같고 분할/속도표도 일치했다.240개 Loss 식을 직접 대조했고 동결 소스50개 hash가 유지됐다. [시작 감사 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0887). 이 기록은 시작 당시의 검증이며 전체 완료 결과와 자동 분기는 위 최종 표를 따른다.
