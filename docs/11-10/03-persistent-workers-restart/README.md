# Persistent CUDA workers 수정 및 100명 재실행 계획

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


작성일: 2026-11-10

사용자가 승인한 수정 방향은 Client/Server별 연산 스레드와 CUDA stream을 유지하고 라운드 작업만 교체하는 것이다. 기존 실패 소스·모델·결과를 보존한다. 구현은 현재 세션에서 진행하며 최종 독립 코드 검토를 받는다.

**Goal:** Gradient/Adam/W2/FCFS 의미를 유지하며 native cuBLAS workspace 누적을 멈추고 예정된 GPU0 세 방법을 다시 시작한다.

**Architecture:** trainer 소유의 고정 daemon worker 슬롯과 고정 CUDA stream을 사용한다. 기존 라운드 closure, 장벽, Future, 전송, GPU event/drain은 유지한다. 정상·예외 종료에서 명시적으로 worker를 닫는다. cuDNN은 기존 수치 조건을 유지하도록 `enabled=False`를 명시하고 활성화 실험은 섞지 않는다.

**Tech Stack:** 기존 PyTorch2.4/CUDA/hsfl-keepalive/Mininet, 신규 의존성 없음.

**Spec:** 사용자 최신 지시 및 [확인된 메모리 원인](../02-vgg5-memory-root-cause/README.md).

## Global Constraints

- GPU0만, busy면 skipped_busy 중지/외부 대기큐 없음. GPU1 미사용.
- VGG5 cut2·100×500·B128/last116·NonIIDα.1·seed42·Adam.001·FLOPs·80Fast20Slow·round±10% 유지.
- 원래 v6 Prototype+Slow SD10%/W2 → SplitFedV2 → FedOptima, 각 fresh. 최근10공식평가평균 strictly>75% 또는36000초. FedOptima 관측은50k완료localvisits.
- 새 결과 `src/results/20261110_vgg5_100_persistent_gpu0/`, 동결 후 관리/학습소스 변경 금지. 각방법 표준4그림 및 비교2곡선 자동 저장.
- 기존 결과·기존7모델/registry·원래실패R21 checkpoint 보존. Git 저장소가 없어 SHA/diff로 변경을 기록한다.

## Review Focus

1. 실패한 worker가 남으면 다음 round에 슬롯을 재사용하지 않으며 종료를 bounded하게 처리할 것.
2. executor/task가 round closure나 CUDA tensor를 다음 작업 후까지 붙들지 않을 것.
3. 고정 thread가 바뀐 round의 stream/main-ready event 및 per-client RNG를 올바르게 사용할 것.
4. 원래 W2 두 batch 평균/Adam1회와 SplitFedV2 매batch1회가 유지될 것.
5. deadline·정리 실패가 원래 학습 오류/status를 덮지 않을 것.

## Task 1 — 자원 수명 수정

Files: 신규 `src/utils/na_sfl_async_resources.py`, 수정 `src/utils/deit_async.py`, `src/utils/na_sfl_run.py`, `src/utils/sflv2.py`; 제어 검사 `src/tests/test_na_sfl_async_resources_control.py`.

- [x] worker thread identity 재사용, 동일slot 동시제출 거절, task reference 해제, 예외 전파, bounded close 검사를 먼저 작성하고 RED 확인.
- [x] `AsyncResources(device, count)`, `task(target,args,name,daemon)`, `close(timeout)`, owner별 `get_async_resources`/`close_async_resources`를 구현하고 GREEN 확인.
- [x] actor의 stream/thread 생성만 연결하고 정상/실패 run 종료의 명시 close를 추가한다.

## Task 2 — CUDA 학습 의미·메모리 검증

- [x] 같은 초기값/고정순서에서 기존 primitive와 고정 worker의 원래Hybrid W2/SD·Proto gradient·Client/Server Adam state를 CUDA로 비교한다. SplitFedV2도 포함한다.
- [x] 실제 actor2R smoke의 job수·selected SD수·step수·동일초기화/partition·pending graph/전송drain/worker종료를 감사한다.
- [x] 실제100명 다중round(이전22R OOM 경계보다 긴24R)의 종료allocated 추이를 검사한다. Test 없는 수명진단으로 정확도 결과와 구분한다.

## Task 3 — 동결·실행

- [x] 별도 launch source에 기존649의10시간종료기능을 보존하며 수정 연결. 원래/수정 SHA 및 변경파일 diff 기록.
- [x] 세 실제Mininet Smoke, 종료/deadline 제어, 보존hash, 독립검토 통과.
- [x] GPU0idle 재검사 후 세방법 supervisor 시작. 실제CUDA child/진행상태를 확인하고 시작을 완료로 보고하지 않는다.

## 진행 기록

**수정·사전검증을완료했고2026-11-10 14:48KST 본학습을시작했다.** 실제상태는아래후속기록과 `recovery_01/status.json`으로판정한다. 세방법완료는아직아니다.

고정순서CUDA 비교는Fast W2/Slow Hybrid W2/SplitFedV2 각각2회씩, cut gradient·Client Gradient·가중치·BN buffer·Client/Server Adam state의CUDA tensor518개에서 **최대절대오차0**을 확인했다. Adam step CPU scalar는 메타데이터로 정확히 비교했으며 모델 연산은 모두CUDA다. 첫 비교기의메타데이터검사실패/첫100명진단의logger누락은 학습소스변경없이 검사기만 수정했고 실패이력을 보존했다.

모델 없는 관리/자원/종료·분할·실패그림 검사는19개 통과했다. 독립검토의 Important1(실패 시 네 그림 누락)은 관리 fallback을 추가하고회귀RED→GREEN으로 수정했다. 원래 오류/status/checkpoint를 유지하며 충분한 완료 기록이 있을 때 FAILED·tail미측정표시4종을 생성한다. FedOptima는 실제비동기SDsamplebuffer 단위를 검사했다. lifecycle 구현의 Critical/Important 알고리즘 변경은 발견되지 않았다.100명24회 안정/실제Mininet Smoke는 별도 진행한다.

### 100명 메모리 수명 검증 완료

100×500장·24회·총1.2M local visits/Server9600Steps/Client4800Steps를 실제CUDA actor/typedTCP로 완료했다. 종료allocated는24회 모두 **1,152,715,776bytes(1.073550GiB)**로 같았다. reserved는7.565→8.826GiB로 캐시 확보가 있었지만 실제 보유할당 증가는0이다. 101개worker및각worker의stream배정벡터가동일하고, 매회 pending graph0·전송drain·전체샘플/step수·마지막worker종료를 검사했다. TCP는loopback이며Mininet shaping/Test/모델전송은 제외했으므로 본학습/정확도 결과로 취급하지 않는다.

- [원시24회 메모리·검증결과 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1330)
- [메모리PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1331) / [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1332)
- [CUDA 수치동일성 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1333)
- [19개 제어검사 XML — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1334)
- [독립검토와 보완기록 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1335)
- [기존649/관리11/모델8 보존감사 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1336)

새source651·관리16·canonical186을동결했다. 기존실패R21자체모델까지보호목록에추가해 총8모델·registry를보존한다. **2026-11-10 14:38KST supervisor727920/Smoke v6 child727928로세실제Mininet Smoke를시작했다. 이 시각은본학습시작/완료가아니다.** [실시간상태 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1337)와각 `audits/`를우선한다.

### 실행/종료 조건

`recovery_01/run.py --main-only`는 CUDA동일성·100명24회안정·독립검토·세SmokePASS가모두있어야실행된다. 각child직전GPU0idle을재확인하며외부점유면대기없이중지한다. 세방법모두fresh이고최대36000초의합은30시간이다. 목표가빠르게충족되면해당방법은조기종료한다. Native budget은초기모델배포/초기평가/FedAvg/정규평가를포함하며최종파일정리는별도wall이다. FedOptima는기존비동기clock/50k완료visits공식관측을유지한다.

```bash
docker exec -d -w /workspace/HSFL/src \
  -e CUDA_VISIBLE_DEVICES= -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=2 \
  hsfl-keepalive bash -c 'exec python -u results/20261110_vgg5_100_persistent_gpu0/recovery_01/run.py --main-only > results/20261110_vgg5_100_persistent_gpu0/recovery_01/supervisor_main.log 2>&1'
```

실행중이면위명령을중복실행하지않는다. 본학습시작은후속기록/status.json으로확인한다. 각완료실행의 `standard_plots/`에는 accuracy_vs_round, accuracy_vs_time, representative_round_timeline, maximum_queue_snapshot PNG/PDF네쌍이있고,비동기는실제samplebuffer/관측window를사용한다. 실패시충분한완료raw가있으면 `failure_report/standard_plots/`에FAILED·tail미측정을표시한다. 방법완료마다comparison.csv/JSON·세방법정확도–라운드/실제시간곡선을갱신한다.

### Smoke 관리 감사 복구

v6는 실제2R를정상완료했고모델전송/전체50k/Client200·Server400steps/round·전송close/drain·4그림을저장했다. 최초관리감사는101개의stream객체가서로다른물리stream이어야한다는잘못된assert로멈췄다. 실제PyTorch pool은32개물리stream을공유하며중요한조건은각worker의배정벡터가round간유지되는것이다. 학습코드·수치·완료된v6Smoke에문제는없었고재학습하지않는다.

원래source651/관리16·실패status/log는그대로보존하고 **복구관리2파일**만 `recovery_01/`에추가했다. 정상alias허용/101개고유worker/벡터길이검사3개RED→GREEN후SHA동결했다. 복구관리자는완료된Smoke를원시감사재사용하고나머지두방법만진행한다. 원래실패상태는이력이며 **현재상태는[recovery_01/status.json — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1338)·[recovery_pointer — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1339)** 을따른다. 원래supervisor를다시실행하지않는다.


## 세 실제 Smoke 완료 및 네 그래프

제어19+복구3/CUDA518텐서0오차/100명24회/세MininetSmoke/보존SHA최종감사PASS다. v6는2R 목표종료,SplitFedV2는55초deadline과불완료tail정리,FedOptima는실제50k-visits비동기관측을검증했다. 세방법초기Client/Server hash·partition/data SHA가같다. Smoke정확도를본학습성과로보고하지않는다.

v6: [라운드–정확도 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1340) · [시간–정확도 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1341) · [대표타임라인 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1342) · [최대Queue — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1343)

splitfedv2: [라운드–정확도 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1344) · [시간–정확도 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1345) · [대표타임라인 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1346) · [최대Queue — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1347)

fedoptima: [라운드–정확도 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1348) · [시간–정확도 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1349) · [대표타임라인 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1350) · [최대Queue — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1351)

모든경로에동일이름PDF와four_plot_manifest.json도있다. SplitFedV2는완료관측이1R이고deadline tail큐미측정범위를명시한다. FedOptima는비동기window/실제SDsamplebuffer이며존재하지않는round장벽을추가하지않는다.

## 본학습 실제 시작 확인

**2026-11-10 14:48:09KST supervisor775412/v6 child775426으로fresh본학습을시작했다.** GPU0 UUID `GPU-7d535c37-129f-638e-71e0-06eeae4751f5`의CUDAprocess를확인했고GPU1은사용하지않는다.14:49:43KST 조회에서v6는2R/마지막17.25%로진행중이었다. 이것은초기진행값이며완료결과가아니다. 이후현재값은[복구상태 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1352)를따른다.

[시작·보존·설정확인 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1353)에서실제100×500/B128/seed42/SlowSD.1·최근10평균>75또는36000초,651source/16관리/2복구·8모델·registry보존과문서23개링크를검증했다. 본학습learning-contract식별자는원래실패실험과동일한 `7184fbdf6b`다. 실행은v6→SplitFedV2→FedOptima순이며뒤의두본학습은아직미시작이다. 완료여부는상태와각main감사/최종completion_audit로판정한다.
