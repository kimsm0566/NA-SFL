# 100명 실험 Early Stopping 추가

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


작성일: 2026-11-10

## 완료 확인 — 2026-11-11

세 방법 모두 **2026-11-10 19:50:20 KST에 완료**됐다. [최종 상태 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1354)와 [완료 감사 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1355)는 각각 `completed`, `passed`다. 아래의 적용 당시 진행 상황은 과거 이력이다.

| 방법 | 완료 공식 평가 | 마지막 정확도 | 최고 정확도 | 마지막 10회 평균 |
| --- | ---: | ---: | ---: | ---: |
| NA-SFLv6 | 188 round | 61.26% | 67.16% (R178) | 63.677% |
| SplitFedV2 | 46 round | 56.35% | 58.34% (R36) | 55.839% |
| FedOptima | 49 비동기 관측 | 15.70% | 21.15% (관측39) | 18.226% |

모두 최고 공식 Test 정확도를 갱신하지 못한 평가가 10회 연속 이어져 `early_stopping`으로 종료했다. 목표인 최근 10회 평균 75% 초과에는 도달하지 못했다. FedOptima의 관측 단위는 완료 local visit 50,000회이며 동기 global round와 동일하지 않다. 방법별 종료 시점과 학습량이 다르므로 동일 예산 비교로 해석하지 않는다.

정확도 비교: [라운드·관측 기준 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1356), [실제 누적 시간 기준 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1357), [비교 CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1358).

각 그림은 PNG와 같은 이름의 PDF, `four_plot_manifest.json`을 함께 저장했다. v6의 시간·큐 범위는 마지막 안전 checkpoint까지 완료된 round이며 취소된 미완료 tail은 제외한다. FedOptima는 실제 비동기 관측 window와 SD sample buffer를 표시한다.

| 표준 그래프 | NA-SFLv6 | SplitFedV2 | FedOptima |
| --- | --- | --- | --- |
| 라운드/정확도 | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1359) | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1360) | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1361) |
| 시간/정확도 | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1362) | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1363) | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1364) |
| 대표 라운드 타임라인 | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1365) | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1366) | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1367) |
| 최대 대기 큐 스냅샷 | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1368) | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1369) | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1370) |

## 기존 적용 기록

사용자 지시: 최근10라운드 성능향상이 없으면 중지한다. 기존75% 목표·방법별10시간 상한에 조건을 추가한다.

정의: 최고 공식Test 정확도를 **strictly** 갱신하지 못한 평가10회 연속이면 `early_stopping`이다. min_delta=0, 동률은 미개선, 새 최고는 대기0. Native는global round, FedOptima는50k local-visits마다의공식평가를사용한다. best모델복원은추가하지않고마지막완료모델1개를보존한다.

계획(`writing-plans`, `test-driven-development` 적용):

- [x] 모델 없는 patience회귀: 정확도동률/재개선/10회경계/invalid입력/현재실험이력복구를RED→GREEN으로검증.
- [x] 새 `src/results/20261110_vgg5_100_early_stopping_gpu0/` 소스사본에만정상EarlyStop을연결한다. 기존651source/16관리/복구2·8모델을보존한다. 다음SplitFedV2/FedOptima의학습·초기화·데이터·네트워크는유지한다.
- [x] 현재v6는이미메모리에적재된동결코드라hotpatch하지않는다. 기존부모의후속자동launch를제어하고,새감시자가완료평가이력을복구해연속10미개선시협력취소한다. native의취소상태/오류는원시이력으로보존하고별도authorized early-stop보고/마지막안전checkpoint일치감사/4그림을생성한다. checkpoint에없는미완료tail은정확도에포함하지않는다.
- [x] 현재v6가자연종료하더라도부모가이전조건의후속작업을실행하지않게소유권을인계한다. 중단/오류시프로세스를멈춘상태로방치하지않는다.
- [x] 신구소스·보존SHA/종료단위·표준4그림/실행흐름독립검토뒤새감시·후속실행을시작한다. GPU0만,후속child직전busy면skip.

원래진행이력은[고정worker 재실행](../03-persistent-workers-restart/README.md)을따른다. 새판정은적용시점의이력을기준으로현재best·미개선횟수를복구하며과거에이미지나간plateau시점을소급종료점으로고르지않는다.

## 적용 완료와 현재 상태

**현재실험을재학습하지않고EarlyStop감시를적용했다.** 2026-11-10 18:45KST 확인에서185R완료/최고67.16%(R178)/연속미개선7회였다. 새최고가나오면카운터0,나오지않으면188R평가뒤10회조건을충족한다. 이수치는진행확인시점이며[실시간상태 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1371)·[현재patience — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1372)가우선이다.

기존부모775412는후속방법을이전정책으로실행하지못하도록SIGSTOP상태다. **CUDA학습child775426은계속진행한다. 부모를임의로SIGCONT하거나예전supervisor를중복실행하지않는다.** 새 `watch_current_v2.py`가종료시부모SIGTERM→SIGCONT로기존의협력취소·bounded cleanup을사용한다. 현재미완료tail은취소되고마지막안전checkpoint의완료round만성적으로인정한다. 종료요청과완료checkpoint사이에추가완료round가있으면두번호를따로기록한다.

`continue.py`는현재v6의종료를확인한뒤동일실험군의SplitFedV2→FedOptima를새조건으로실행한다. 기다리는대상은기존사용자승인v6이며,외부GPU작업을대기큐에넣지않는다. 후속child직전GPU0busy이면skipped_busy중지다. 현재v6가실제오류로종료한경우에는실패4그림/상태를남기고후속실행을차단한다. 자연75%/10시간종료도EarlyStop으로표시하지않는다.

## 검증과 보존

- **22개모델없는검사PASS**: patience12/두실제제어기와config보존5/실제CPUprocess신호안전2/종료원인·checkpoint보고3. 모델연산·GPU검증을추가실행하지않았다. [검사XML — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1373).
- 독립검토Important3을모두수정했다. 감시오류시이전정책복귀→v2에서부모SIGTERM을먼저예약하고재개(실제CPUprocess RED→GREEN),실패4그림helper동봉,실제실패/자연종료/승인EarlyStop을그림생성전에분류(RED→GREEN). 승인EarlyStop의best·미개선카운터를checkpoint내요청시점prefix와대조한다.
- **새source652/관리19동결**,변경은종료정책4파일+신규helper1개뿐이다. 학습Loss/Gradient/optimizer/model/data/network변경없다. 기존source651/관리16/복구2·canonical186·8보호모델/registrySHA동일성을확인했다. [감사·리뷰 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1374).
- 원래watcher는동결보존하고검증된v2로교체했다. CUDAchild를멈추지않았으며[인계기록 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1375)을남겼다. [적용확인 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1376).

기존CUDA518tensor동일성·100명24회메모리검증·세MininetSmoke는학습경로가같으므로보존·참조했다. 이번변경은순수종료제어여서활성GPU에서별도의학습/검증을겹쳐실행하지않았다.

## 파일과 산출

새관리진입점은 `src/results/20261110_vgg5_100_early_stopping_gpu0/continue.py`,현재감시기는 `watch_current_v2.py`다. 이미실행중이며중복실행하지않는다. `current_stopped.json`이생성되면 `finalize_current.py`가원래checkpoint를CPU로deserialize하여metadata만읽는다. 모델Forward/Backward/재평가는없다. 원래native취소상태/예외로그/원시결과는바꾸지않는다.

현재v6보고는 `current_v6_report/standard_plots/`,후속두방법은각native run의 `standard_plots/`에다음네PNG/PDF를저장한다: `accuracy_vs_round`, `accuracy_vs_time`, `representative_round_timeline`, `maximum_queue_snapshot`. 현재미완료tail큐는미측정으로명시하며실제elapsed는마지막완료Test까지다. 실제비동기FedOptima는50k-visits관측window/SDsamplebuffer를유지한다. 완료마다비교CSV/JSON·라운드/시간정확도곡선도갱신한다. 아직방법종료전이므로새완료그래프는생성전이다.
