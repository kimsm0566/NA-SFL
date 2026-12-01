# Original NA-SFLv6 IID GPU1 — 약2시간 비교

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


작성일:2026-11-08 (Asia/Seoul). [실제 상태 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1201)와 실행별 status/log가 우선한다. **16:16 KST에 완료 감사와 자동 비교 출력까지 정상 종료했다.** 아래 실행 시작 기록은 이력이다.

## 완료 결과와 FedOptima IID 비교

두 방법 모두 같은 GPU1·seed42·Client별 IID3,000개 IDs·동일 초기 Client/Server·ResNet18/cut2·새FLOPs/±10% 링크 목표에서 약2시간 실행했다. 원래v6는DualBN/MSE/Prototype+RandomSD10%/W2를 유지했다. FedOptima는 원래 비동기 Aux/counter schedule을 사용하는 환경 적응 실행이다.

| 지표 | 원래 NA-SFLv6 IID | FedOptima IID |
|---|---:|---:|
| 최종 Test 정확도 | 85.63% | 87.02% |
| 관측 최고 Test 정확도 | 85.98%(R77) | 87.49%(평가253) |
| 마지막10회 평균 | 85.148% | 86.500% |
| 마지막5회 평균 | 85.408% | 86.384% |
| 최초70% 도달 | 21분14초 | 8분18초 |
| 최초80% 도달 | 43분24초 | 19분20초 |
| 최초85% 도달 | 1시간37분11초 | 45분00초 |
| 완료 round/관측 평가 수 | 79 | 276 |
| Client 학습 visits | 2,370,000 | 8,309,040 |
| Server optimizer steps | 18,960 | 25,125 |

이 IID 실행에서 FedOptima의 마지막10회 평균은1.352%p 높고 목표 정확도에 더 빨리 도달했다. 반면 같은30k방문 평가 인덱스에서는 원래v6가 높다. 비동기 FedOptima는 시간 안에 약3.51배 Client visits를 처리했으므로 **시간 그래프와 방문 수 기준 그래프를 함께 해석**한다. Fed의276은 global 동기 FedAvg round가 아니라 비동기30k local-visit 관측 window다. 둘의 optimizer/SD업로드/집계/평가주기와종료경계도다르므로 논문원본 완전재현이나 단일구성요소의 인과효과로 표현하지 않는다.

### 두 곡선을 겹친 그래프

- [시간–정확도 PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1202) · [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1203)
- [30k방문 round/관측 인덱스–정확도 PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1204) · [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1205)

시간 축은 학습·모델통신/FedAvg·평가를 포함한 실제 누적시간이다. 두 방법 모두 초기 모델배포를 남기며, v6에만 있는 최초 Test의 실측7.460807초만 비교 곡선에서 뺐다. native 원시 최종평가 elapsed7206.673787초는 보존하고 그래프에서는7199.212980초다. Fed 마지막평가는7175.463195초이며7200.000245초에 hard stop했다. native7200초 제한은 초기배포/최초Test 뒤부터라 정확히 같은 종료시각/완료방문수를 주장하지 않는다. TTA는 관측 Test의 **최초 crossing**이며 연속 유지 조건이 아니다.

### 시스템 측정

| 지표 | 원래v6 IID | FedOptima IID |
|---|---:|---:|
| Fast Client 모델work idle | 93.36% | 82.72% |
| Slow Client 모델work idle | 93.66% | 85.20% |
| Server 서비스 idle | 62.88% | 73.80% |
| 전체 UL /DL(application wire, decimalGB) | 261.978 /261.987 | 429.961 /8.229 |

위idle은 초기평가 뒤의 전체 계시구간을 분모로 하며 round FedAvg/Test 대기도 포함한다. Fed는Server Test 중 Client가 계속 학습하는 비동기 구조다. 물리GPU 사용률이 아니다. native 학습구간만의 Fast/Slow/Server 서비스 idle은91.86/92.22/54.45%로 별도 보존했다. 통신은 모델/FedAvg·초기모델을 포함하고 TCP/IP/link overhead는 제외한다.

### 각 run의 표준 네 그림

| 방법 | 라운드/관측–정확도 | 시간–정확도 | 대표 라운드/관측 타임라인 | 최대 큐/실제버퍼 |
|---|---|---|---|---|
| 원래v6 IID | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1206) | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1207) | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1208) | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1209) |
| FedOptima IID | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1210) | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1211) | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1212) | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1213) |

같은 폴더에 PDF와four_plot_manifest.json도 있다. v6는완전수신→서비스대기Job FIFO, Fed는실제counter scheduler의SD sample buffer를그린다. 서로단위를바꾸거나큐0을서버idle로해석하지않는다.

### 완료 확인

실제79R/18,960Jobs·2,370,000visits/Client9,480Steps·Server18,960Steps·전원CUDA/ceilSD/원래Loss·DualBN·W2·rounddrain·네트워크closed·기존6checkpoint보존·자기최종1개별도저장 감사를 통과했다. source180/관리10은변경되지않았다. 후속CPU조회에서원시정확도와비교JSON의일치,기존58개nativeartifact/비교그림hash,양쪽표준8쌍PNG/PDF,최종checkpointhash를새로확인했다. 새학습·GPU재평가·GPU회귀suite·모델변경은없다.

근거: [자동 비교 JSON — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1214), [비교 CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1215), [원시결과 재확인 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1216), [본학습 완료감사 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1217).

사용자가 기존 FedOptima IID와 같은 환경에서 **원래 NA-SFLv6**를 요청했다. 완료된 RatioOpt A 조건의 검증된180개 소스를 hash 확인 후 `launch_source/`에 바이트 그대로 복사했다. 학습 코드 수정은0개이며, config의 분할만 IID로 바꾸고 새 실행 경로/시간 예산을 지정한다. RatioOpt, class-aware, GradEst, Contrastive는 사용하지 않는다.

| 항목 | 설정 |
|---|---|
| 모델/데이터 | CIFAR-stem ResNet18 / CIFAR10 train30k, official Test10k |
| Client/cut/batch | Client10×3,000 / cut2 / B128·마지막56·drop_last=False |
| 분할 | seed42 기존 IID allocator, 완료된 FedOptima IID와 Client별30k ID까지 정확히 동일 |
| 원래v6 | Fast fullSD, Slow0/5 RandomSD10%+Prototype, W2 두 Forward/각gradient1/2/Client한Step |
| Loss/BN | 원래0.8SD+0.2(ProtoCE+0.1MSE), DualBN, Server Job당한Step |
| 최적화 | Adam.001·wd.0005·betas.9/.999·eps1e-8, seed42, FP32/TF32 off |
| 연산 | 기존 HASFL FLOPs/FLOPS 그대로, Client ID별Uniform[1,2]TFLOPS·공유Server20TFLOPS |
| 실제 링크 | Fast8 UL/DL100/100Mbps, Slow0/5 20/50Mbps, RTT10ms, 방향별round별독립±10%, seed42 |
| 전송 제어 | 원래v6 send_buffer_sd3/W2, FedOptima credit1과 구분 |
| GPU | GPU1 Quadro RTX5000, UUID GPU-029a0a4c-92bf-adf8-8c9f-2b082a20dd50 한 장에 Client/Server 공유 |
| 본학습 예산 | CLI max-wall-time-s7200, 충분히 큰round cap10000; 고정100R/정확도 조기종료 없음 |

기존 CLI의7,200초 clock은 **초기 모델 배포와 최초 Test가 끝난 뒤** 시작한다. 그 뒤 학습, FedAvg, round별 Test, 진행 기록을 포함하며 **현재 drained round가 끝난 뒤** 시간 제한을 확인한다. 따라서 종료 요청은 최대 한round만큼7,200초를 넘을 수 있고, 마지막 checkpoint는 해당 완전 round 경계 모델이다. FedOptima의7,200초는 최초 모델 배포부터이며 비동기 중간 시점 hard stop이므로 정확히 동일한 종료 clock이나 방문 수라고 주장하지 않는다. 비교 곡선에서는 native에만 있는 최초 Test의 실측 시간을 빼고 모델 배포는 양쪽 모두 남긴다.

GPU1을 사용하기 직전 각 child에서 idle UUID/compute-process/free-memory를 읽는다. 다른 프로세스 점유 또는 busy가 확인되면 `skipped_busy`로 기록하고 대기·큐잉·다른GPU 실행을 하지 않는다. GPU0는 사용하지 않는다. 모든 Python/학습/분석은 기존 `hsfl-keepalive` 컨테이너에서 실행하며 패키지 설치·새 컨테이너·GPU 회귀 suite·CPU 모델 forward/backward는 없다.

원래180개 소스는 변경하지 않고 CLI wrapper가 checkpoint 등록 함수만 소유final1 유지로 대체한다. 기존 registry의5개와 FedOptima IID의 추가1개, 총6개 checkpoint의 path/bytes/SHA256 및 registry bytes를 먼저 동결했다. 새 최종 모델을 전역 registry에 등록하거나 기존 모델을 prune하지 않는다. Smoke의 임시 모델은 finite/hash 확인 후 폐기하고, 본학습은 자신의 최종1개만 보존한다. 실패한 새 실행의 자신의 final은 소유경로 확인 후 별도 삭제 대장을 남기고 폐기하며, 원시 지표·source snapshot·기존6개는 보존한다.

기존 runtime hook으로 네 종류 표준 그림을 PNG/PDF로 생성한다: round/accuracy, measured wall/accuracy, 중앙값 round의 실제 full-payload 도착·Server service·큐 timeline, 전체 최대 큐 시점의 실제 대기/처리 snapshot. Native drained FIFO job queue와 FedOptima의 counter-scheduled SD sample buffer는 단위와 경계를 구분한다. 자동 비교는 정확도/시간/실제 TCP wire bytes/Fast·Slow·Server work-idle을 저장하고, 단일seed·서로 다른 알고리즘/평가·집계/프레임/종료경계의 영향을 함께 명시한다. Work-idle은 padded model work interval 정의이며 물리GPU utilization이 아니다.

준비 단계 모델 없는 제어검사4개는 busy-beforeSmoke, busy-beforemain, 중복 실행의 상태 보존, 다른GPU 프로세스 무시/선택GPU 프로세스 거부를 통과했다. 기존 CIFAR30k IID IDs와 FedOptima Client별 IDs가 같고 config 유효성, 원본180 source 불변, 기존6개/registry SHA 보존을 확인했다. 실제2R CUDA/Mininet Smoke를 수행하고 모든 방문/업데이트/ceilSD/집계/drain/bytes/원본loss/BN/W2/표준4그림/자체모델폐기를 감사한 뒤 fresh7,200초를 실행한다. **Smoke 시작이나 본학습 시작은2시간 완료를 뜻하지 않는다.**

실행 command는 컨테이너 `/workspace/HSFL/src`에서 GPU1 UUID만 노출한 `python -u results/20261108_na_sfl_v6_iid_gpu1/worker.py --phase smoke`, 그 완료 감사 후 `python -u results/20261108_na_sfl_v6_iid_gpu1/supervise.py --main-only`다. 관리자 `status.json`, 각 `*_launch.json`/`*_result.json`/`*_audit.json`과 로그가 실제 상태 근거다. 실행 소스와 wrapper/관리 map을 본학습 시작 전에 동결하고 이후 수정하지 않는다.

## 실제2round Smoke 완료

14:05 KST에 GPU1 idle을 확인하고 시작한 Smoke는exit0으로2round를 완료했다. 총60,000 Client visits/480Jobs/Client240Step/Server480Step, Slow선택610SD/round, B128→13·마지막56→6, DualBN SD/Proto 각480counter, 30k Prototype count/round, 전체480Job loss수식 오차<1e-6, 두gradient의groupmean1/2와Client한Step을 감사했다. 최종Test44.13%는2round 기능 확인값이며 본학습 성능이 아니다. 최초모델배포/초기평가를포함한 원시 through-Test174.194초, peakallocated10.04GiB/reserved15.47GiB였다.

모든round queue/graph/Future/thread/stream/실제TCP가drain되고Mininet closed/cleanuperror0, 네그림PNG/PDF8개 및56artifacthash, FedIID와정확한Client별IID IDs/초기Client·Serverhash/compute·link표, 기존6checkpoint와registry bytes보존, 자신의Smoke checkpointfinite후폐기를 확인했다. 실제Smoke에 쓰인관리10파일은별도보존했고, 이후독립검토에서지적한post-run검증실패시ownfinal잔존경로만관리사본에보완했다. 이보완은7개 모델없는control로확인하고본학습관리map을재동결한다.

원시Smoke와기존FedIID276평가를읽는비교출력검사도수행했다. 정확도/시간/실제wire/idle CSV·JSON·비교PNG/PDF4개가생성되고idle값범위를검증했다. `smoke_comparison_validation/`은출력pipeline검사용이며본학습최종비교가아니다. Native Test배치는원래A의250, FedOptima는128이며둘다공식Test10,000개를평가한다. 이평가·집계·clock 차이는최종비교에도명시한다.

## 본학습 실제 시작

2026-11-08 14:14:02.512 KST에 supervisor536093 / child536101로 GPU1 fresh 본학습을 시작했다. 직전 manager/worker 양쪽 GPU guard는 idle/compute process0으로accepted였다. 실제 첫drainedround는30,000visits/Client120/Server240Step과Test33.32%를완료했고GPU연산/큐drain을확인했다. 첫실제round origin에따른clock시작은약14:14:23 KST,7,200초임계는약16:14:23 KST이며현재round완료와정리/파일생성이이어진다. 이시작/첫round는2시간완료나최종성능이아니다.

독립재검토는실패후ownfinal폐기보완과source180+관리10hash를재확인해중요한잔여blocker없음으로결론냈다. 본학습시작후에도190개동결hash와기존6checkpoint/registrybytes가일치했다. 현재상태는`status.json`,원시로그는`main.log`,정확한경로/예정은`launch_confirmation.json`을따른다. 완료후`main/na_*/standard_plots/`의4종PNG/PDF와root`comparison.json/csv`·`comparison_accuracy_vs_round/time.png/pdf`를자동저장한다.
