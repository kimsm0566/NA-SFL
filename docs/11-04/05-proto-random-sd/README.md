# NA-SFLv5 — Prototype + Random SD10% Hybrid

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


2026-11-05 사용자 지시로 이 완료된 Hybrid를 **NA-SFLv5**로 명명했다. 원래 실행 method `na_sfl_proto_random_sd`, run ID/config/동결 소스는 보존한다. [v1~v5·SplitFedV2 통합 비교 그래프](../../11-05/01-na-sfl-v1-v5-comparison/README.md).

작성일: 2026-11-04. 사용자 [명세](spec.txt)·[계획과 판단](PLAN.md)을 따른다. **GPU1에서 100round를 정상 완료했고, 기준선 대비 마지막10round 평균 정확도가 +6.180%p 개선됐다.** 본 학습은16:11~19:26 KST이며 학습·평가 누적3시간13분42초, 초기화·저장까지 포함한 실행시간3시간14분05초다. [완료 상태 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0888), [원시 결과 완료 감사 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0889).

## 100round 최종 비교

두 조건 모두 같은 Quadro RTX5000 GPU1·seed42·초기 Client/Server·10×3000 Dirichletα.1 분할·데이터·라운드별±10%속도표를 확인했다. Fast0.8:0.2·Dual BN은 유지했으며 각 조건 300만 visits, Client/Server 각24,000updates다.

| 지표 | 기존 v3 Dual BN0.8:0.2 | Prototype + Random SD10% |
|---|---:|---:|
| 마지막10round 평균 | 62.453% | **68.633% (+6.180%p)** |
| 최종 Test | 60.44% | 65.80% |
| 최고 Test | 66.70% (r83) | 71.44% (r98) |
| 최초70% / TTA70 | 미도달 / N/A | r75 / 2시간24분07초 |
| 초기배포~평가 누적 | 3시간13분10초 | 3시간13분42초 (+32.169초) |
| 학습 Job UL | 317.851GB | 325.850GB (+2.517%) |
| 학습 Job DL | 317.829GB | 325.827GB (+2.516%) |
| 모델배포/FedAvg 포함 총UL | 320.571GB | 328.570GB |
| 모델배포/FedAvg 포함 총DL | 320.576GB | 328.574GB |
| Slow2명 Job UL | 3.247GB | 11.246GB (3.463배) |

GB는10진수이며 application framing까지 포함한 실제 wire bytes다. TCP/IP/link overhead는 제외한다. Slow의 SD61,000개를 추가해 전체 Job통신은약2.52%늘었지만,Fast8명이전체SD를계속보내므로그룹별증가율은다르다. Slow float payload는전체Slow SD를보낼때와비교해85.709%작다. 이절감률은전체SD대비이고,위2.52%증가는기존Proto-only대비다.

이번 단일seed에서 일부 원본SD를 보완하는 구성의 정확도 개선을 관측했다. 다만 Slow의 Proto계수도1.0→0.2로 바뀌고 Slow선택SD가SD BN통계를 갱신하므로, 정보량만의 인과 기여도를 분리한 결과는 아니다. 최초70%에 도달했지만 마지막10round 평균68.633%·최종65.80%여서70%를 안정적으로 유지했다고 해석하지 않는다. live FCFS 순서 차이도 포함한다.

[정확도 비교 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0890)

[시간 기준 곡선 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0891), [정확도·시간·통신 비교CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0892), [그룹별 통신CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0893).

완료 후 CPU로 두 조건의 원시100round와 정확도/TTA를 재계산하고 manifest/source hash·실제 최신최종모델5개hash·100개 종료경계의480 TCP frames/송수신byte일치·queue/future/graph drain·network closed/cleanup오류0을 확인했다. Hybrid4,800Jobs·선택SD61,000개·두Server BN domain각24,000회도 대조했다. 학습 소스57개는 실행 snapshot과 일치하고 새 GPU학습·재평가·GPU회귀suite는 추가하지 않았다. 모델은 기존 실험별1개/전역최신5개 정책을 유지하며 원래v3 최종모델의 오래된 초과분은 자동정리됐다. 기준선 Dual BN 및 기존 원시로그/지표/config/snapshot은 보존한다.

## 실제 Smoke 결과와 본 학습 시작

| GPU1 Smoke | 원본SD Test | 누적학습~평가 | Peak allocated | Peak reserved |
|---|---:|---:|---:|---:|
| Round1 | 21.74% | 119.439초 | 5.421GiB | 6.785GiB |
| Round2 | 25.80% | 230.414초 | 5.588GiB | 13.135GiB |

총60,000장·480Jobs·Client/Server각480updates,SlowHybrid96Jobs·선택SD1,220개,두BN domain각480forward/update를확인했다. 전체배치count·초기모델/분할/seed/GPU·실제속도표·입력/응답floatbytes·원시산출물/소스hash·네트워크closed/cleanup오류0을검사했다. 자체모델은finite/hash확인후삭제했고기존최종모델5개대장은변하지않았다. 실제allocated peak는5.421→5.588GiB,allocator reserved는6.785→13.135GiB이며2round로장기간메모리증가부재를입증한것은아니다. Smoke정확도는기능확인이고수렴결과가아니다. [감사JSON — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0894).

최초관리실행은Smoke2round후속도표검사에서멈췄다. 검사에서라운드별동일전송률과함께실행마다달라지는`apply_wall_s`및2/100round에따른scenario hash까지직접비교한오류였다. 학습프로세스가종료된후정확한round/clients/kernel_rates만비교하고각horizon hash는별도생성값으로검사하도록고쳤다. 재현검사RED→GREEN과전체CPU292개·독립수정검토를통과했다.

완료된GPU학습은반복하지않았다. 학습·통신코드는그대로두고관리검사모듈과회귀검사파일2개만변경됐음을확인해원래소스로Smoke를재감사했다. 원래실패status/exception/소스snapshot은보존하고새관리소스는`recovery_01/`에동결했다. [복구근거 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0895), [검사수정로그 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0896). `exception.log`는해결한최초검사실패기록이며현재상태는`status.json`을따른다.

본실험은16:11 KST에별도프로세스로시작했으며Smoke가중치/optimizer를이어받지않았다. GPU0은사용하지않았고실행중Python/YAML을변경하지않았다.19:26 KST 전체완료후자동비교표/곡선/통신/TTA가생성됐다.

첫본학습round를실제로완료했다. Test20.72%·30,000장·Client/Server각240updates·두BN domain각240회,초기배포부터평가누적119.688초다.240Jobs의sample ID/입력hash/label/Prototype class/count가기존Dual BN기준선첫round와같고,Slow48Hybrid에서선택610SD를확인했다.현재활성소스57개hash는수정후동결map과일치한다. [첫본라운드감사 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0897). 이값은정상진행확인이며100round정확도/TTA개선결과가아니다.

## 학습 계약

새 모드는 `na_sfl_proto_random_sd`다. 버전 번호는 붙이지 않는다. Fast8명은 전체 SD를 보내고 서버가 전체 배치 Prototype을 계산한다. Slow0·5는 같은 Client forward의 전체 배치 Prototype과 무작위 SD10%를 하나의 `HYBRID_JOB`으로 보낸다. B128→13개, 마지막B56→6개이며23×13+6=Client당305개, Slow2명610개/round다. 클래스별 배분 없이 비복원 균등 추출하며 `(sample_seed,round,client,batch)`를 SHA256으로 별도CPU Generator에 매핑한다. 모델/분할/증강 RNG를 소비하지 않는다.

서버는 동일 모델에서 원본/선택 SD는SD BN, Prototype은Proto BN으로 forward한다. Fast와Slow Hybrid 모두 `0.8*mean_SD_CE +0.2*(countweighted_ProtoCE +0.1*MSE_Align)`를 한 번 backward하고 Server Adam step1회를 실행한다. Slow의 두 입력leaf gradient를 step전에 복사해 하나의 `HYBRID_GRADIENT`로 반환한다. Client는 같은 원래 그래프의 `[selected_SD,full_batch_prototypes]`에 두 gradient를 동시에 적용하고 Client Adam step1회만 실행한다. 선택 SD는 두 목적 모두에 의도적으로 포함되며 Prototype/global count에서 제외하거나 두 번 누적하지 않는다.

Client별 single in-flight·실제 TCP 수신 완료 순서 FCFS·drain 후 Client FedAvg/optimizer reset·Shared Server Adam persist·round별 Global Prototype1회 갱신을 유지한다. 모든 Test/추론은 원본 SD와SD BN이다. Aux/Pseudo/Residual/Concat/contrastive는 없다.

`--sample-ratio`와`--sample-seed`로 이후 비율을 설정할 수 있다. q=0은 기존 Slow `PROTO_JOB`·`1.0*L_proto`를 그대로 사용한다. 이번 실험은q0.1/seed42만 실행한다. q=1은Proto까지 보내므로 원본SD 단독 대비 통신 절감 조건이 아니다.

## 기준선과 측정

기준선은 [완료된v3 Dual BN0.8:0.2 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0898)다. 원시91~100round 평균은 **62.453%**, 최종60.44%, 최고66.70%,70%미도달, 초기 배포~평가누적11590.075초다. 동일GPU1 Quadro RTX5000 UUID·seed42·모델초기값·CIFAR10 10×3000 partition/data hash·Adam.001/wd.0005·cut2/B128/partial56·F.3/B.6초·라운드별±10%속도표 hash를 대조한다.

학습 Job 통신의 float bytes, labels/classes/counts/indices를 포함한payload, header/8byte prefix를 포함한application wire bytes를 구분한다. 초기모델배포/FedAvg bytes는 network metadata에서 별도로 합산해 모델 포함 총UL/DL도 보고한다. TCP/IP/link overhead는 포함하지 않는다. SD10%는 SD개수 비율이고 전체payload 비율이 아니다.

`per_job.jsonl`, `per_round.csv`, `per_client_round.csv`에 배치/선택/Prototype 수·UL/DL·송신/수신/직렬화시간·queue/gradient/round-end wait·server model compute를 기록한다. Server idle은 training wall−server model CUDA시간이며 통신/관리 시간을 포함하고 물리GPU utilization과 다르다. Primary는 원본SD Test91~100round 평균, TTA70은 최초 평가crossing이고 미도달은null이다. 단일seed/live FCFS 순서 차이를 포함한다.

## 구현과 검증

- `na_sfl_hybrid.py`: 전용 sampling, 두branch retained graph·검증·한 번Client backward/step.
- `na_sfl_proto_protocol.py`, `na_sfl_transport.py`, `deit_async.py`: 두Tensor 입력/응답을 실제TCP frame 하나로 전송, decoded Tensor 사용, identity/shape/count/indices/byte검증, stream/pinned staging·정리.
- `na_sfl_prototype.py`: 기존Fast/Proto 경로를 보존하고 Hybrid 두leaf loss/gradient와Global count를 연결.
- `na_sfl_config.py`, `option.py`, `na_sfl_train.py`, `na_sfl_bn.py`, `na_sfl_run.py`: 새 opt-in method/config/CLI·Client선택·round/BN checkpoint 계약·실행 dispatch.
- `na_sfl_proto_artifacts.py`, `na_sfl_hybrid_experiment.py`: 기존산출물 확장, 기준선검증·2roundSmoke→fresh100round·최종정확도/통신/TTA 비교.
- 신규영구CPU검사4개: sampling/RNG, full-batch mean, 단일그래프gradient reference와masking, sample/count weightedLoss, DualBN/optimizer, q0동일성, 실제TCP부분수신/timeout/변조거부, worker직접/TCP 흐름과실패정리, 지표/기준선설정검사.

[CPU검사 로그 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0899), [전송·Client 검증 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0900), [독립검토 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0901)를 보존한다. CPU검사는 작은합성모델의 수학/프로토콜 계약이고 실제ResNet CPU학습은 아니다. 금지된GPU회귀suite는 실행하지 않는다. 실제GPU검증은 사용자가 요청한Mininet2roundSmoke와100round본학습이다.

## 실행 명령과 산출물

기존컨테이너의단일CLI에서 실행한다. 다음 명령은 실행 전검토를 통과한 뒤 사용하며 같은결과경로에서 중복실행하지 않는다.

```bash
docker exec -d -w /workspace/HSFL/src \
  -e CUDA_VISIBLE_DEVICES=GPU-029a0a4c-92bf-adf8-8c9f-2b082a20dd50 \
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID -e NA_SFL_CONTAINER_NAME=hsfl-keepalive \
  -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 \
  -e MPLBACKEND=Agg hsfl-keepalive sh -c \
  'exec python -u run_exp_main.py --config configs/na_sfl_proto_random_sd.yaml \
   --hybrid-experiment \
   --baseline-reference results/20261104_v3_bn_loss_conditional_seed42/stage_b_bn_dual/na_na_sfl_v3_proto_seed42_k0_82dc60b904_20261103T235310Z_1859ef91 \
   > results/20261104_proto_random_sd10_seed42/suite.console.log 2>&1'
```

`src/results/20261104_proto_random_sd10_seed42/`에변경전소스·입력hash·실행소스snapshot·baseline_reference·CPU검사/검토를저장한다. 실행후`smoke_test/`, `smoke_test_audit.json`, `smoke_passed.json`, `run_100round/`와stage별launch/console/status가남는다. Smoke가실패하면본실험을시작하지않는다. Smoke모델은검증후삭제해기존모델을밀어내지않으며본실험은fresh초기값이다. 본학습중Python/YAML을변경하지않는다.

전체완료후`comparison.csv/json`, `communication_bytes.csv`, `accuracy_by_round.png`, `accuracy_by_elapsed.png`, `summary.json`, `README.md`를자동생성한다. 기존원시결과/config/snapshot을덮어쓰지않으며최종checkpoint는실험별1개·프로젝트최신5개정책을유지한다.
