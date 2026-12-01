# FedOptima 환경 일치 실험

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


작성일: 2026-11-05 (Asia/Seoul). 상태: **05:39 KST GPU1 본학습 정상 완료, 5시간 제한 종료**. [현재 상태 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0929)와 [완료 감사 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0930)를 확인했다.

사용자가 모델/네트워크 환경 일치를 승인하고 종료 조건을 **최근10개 라운드 Test 정확도의 산술평균이70%를 엄격히 초과하거나, 학습 wall5시간에 도달하는 경우**로 확정했다. 초기평가는10개 창에 넣지 않는다. 1라운드는 Client 전체30,000개 완료 sample visits이며 비동기 Client의 각자 epoch와 구별한다. 고정100round/300만 visits 상한과 원본 loss plateau 조기 종료는 적용하지 않는다.

## 완료 결과

2026-11-05 00:39:27~05:39:27 KST, 학습 wall18,000.030초에 `wall_time_limit`으로 종료했다. 최근10평균70% 초과 조건은 달성하지 못했다. 아래 수치는 공식 Test10,000장의 원시 정답수에서 다시 계산했다.

| 지표 | 결과 |
|---|---:|
| 완료 평가 / 30,000-visit 라운드 | 489회 |
| 마지막 평가 Test | 59.56% |
| 마지막10회 평균 | 59.075% |
| 최고 Test | 66.65% (484라운드, 17,738.355초) |
| 최고10회 평균 | 61.523% (448~457라운드) |
| Client 전체 local sample visits | 14,696,936 |
| Server 처리 sample visits / updates | 6,499,584 / 50,778 |

마지막 평가는 학습17,969.858초에 완료됐고, 최종 모델은5시간 종료 후 저장했으므로59.56%는 마지막 평가값이다. 종료 후 모델을 다시 GPU 평가하지 않았다. Client local 학습량과 flow control로 선택해 Server에서 학습한 SD 표본수는 서로 다르다. 489라운드는 전역 완료 sample visits 기준이며 모든 Client가 함께489epoch를 마친 뜻이 아니다.

source/산출물hash·실제TCP byte 보존·네트워크종료·exit0·최종1개/전체최신5개 완료 감사를 통과했다. 결과 조회 시 최종 모델 SHA256도 다시 대조했다. 원시 지표/config/snapshot은 보존했으며 추가 학습·GPU 재평가·회귀suite는 실행하지 않았다. 단일seed42이며 유한SD credit1 보완을 포함하므로 논문 원본 그대로의 재현으로 표현하지 않는다.

[FedOptima 학습 곡선 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0931)

## 성능 저하 조사 — 2026-11-05

완료된 원시 지표/communication/data identity와 실제 실행 소스만 CPU로 대조했다. 추가 학습·모델 forward·GPU 재평가는 하지 않았다. 아래 관측은 확인됐지만 각 요인의 정확도 저하 기여도를 분리한 실험은 없다.

1. **전 Client가 Aux loss로 Client를 갱신한다.** 원본 `AsyncClient.train_split`은 Aux가 있을 때 `criterion(auxiliary_net(pipe_outputs), targets)`로 backward하고 Server gradient는 Aux가 없을 때만 사용한다. 현재10명 모두 이 경로다. 기존 NA-SFLv1/v2에서 느린0/5만 Aux gradient를 쓰고 빠른8명은 Server gradient를 쓰는 목적과 다르다. 현재 강한 Non-IID에서 Client별 Aux가 만드는 표현과 별도 Server의 목적/시점이 어긋나는 것이 원인 후보다. Aux 학습 자체의 실패나 일반화 격차는 이번 로그로 측정하지 않았다.
2. **비동기 집계의 가중치와 BN 통계가 후보이다.** 원본 `AsyncServerModel.fedasync_aggregation`은 staleness가4이하이면 새 Client 가중치0.9,5이면0.081818,9이면0.017647을 사용한다. `get_average_model`은 parameter뿐 아니라 BN running buffers도 같은 가중치로 섞는다. 공개 Config 기본 분할은 `balance_iid`이며 이번 실제 분할은 기존α.1이다. 예를 들어Client0은3000장 중class3이1939장,Client3은class6이2081장이다. 이 차이와 도착 순서가 영향을 줄 가능성이 있으나 실제 집계별 origin/staleness/alpha/BN 변화는 기록되지 않아 어느 집계가 급락을 일으켰는지 확정할 수 없다. alpha0.9가 모든 집계에 적용됐다고 주장하지 않는다.
3. **Server 학습량과 참여 비율이 다르다.** local14,696,936visits 중 Server6,499,584visits로44.224%다. Slow0/5는 local2,899,736 중574,816개(19.823%)가Server에 반영됐고 Fast8명은50.222%다. Slow의전체local비중19.730%가Server에서는8.844%다. class분할이Client마다다르므로 표본 기여도의 불균형이 원인 후보이나 실제 전송label별 빈도를 저장하지 않아 class별 Server분포를 소유ID비율로 대신 단정하지 않는다. Server처리량도30k로환산하면216.653회이므로489개local-visit라운드를기존NA489round와같은학습량으로비교하지않는다.
4. **후반 변동이 크다.** r485→486에서65.39→46.53%(-18.86%p),r300→301에서62.10→29.70%(-32.40%p)다. 마지막50회평균58.3606%/표준편차4.8535%p/범위46.53~66.65%다. 단순히 총local학습량만 부족하다는 설명으로 끝내기보다 집계·표현변화·BN/평가 조합의 안정성을 먼저 확인할 근거다. BN이 원인이라고 확정한 결과는 아니다.

송신 credit1은 이번 환경 어댑터의 명시적 변경이므로 원인 후보에서 제외하지 않는다. `rejected_send_attempt_jobs=0`은 `act_avail` getter에서 pending SD 중 새 송신을 막은 영향을 포함하지 않으므로 credit에 영향이 없었다는 증거가 아니다.44.224%의선택률은원본ACT_CHECK와이보완이함께적용된관측값이며전부보완때문이라고분류하지않는다.

현재의 우선 가설은 **강한Non-IID에서 전원Aux 학습과 비동기 Client/BN 집계가 Server의 표현과 어긋나는 현상**이다. 원인 확정에는 집계별 origin/staleness/실제alpha·모델/BN 변화·SD 생성시점과 현재모델의 버전차를 먼저 기록하고, BN 평가와 집계/송신 정책을 각각 분리해 검증해야 한다. 임의로 여러 설정을 바꿔 재학습하지 않았다. 공개 코드의 기본 실행 경로를 환경에 맞춘 결과이며 이 단일seed만으로 FedOptima 전체의 우열을 결론짓지 않는다.

## 확정 설계

- 기존 `hsfl-keepalive`/GPU1 UUID `GPU-029a0a4c-92bf-adf8-8c9f-2b082a20dd50`, CUDA필수·FP32·TF32OFF. 원본 `run.py`에 opt-in 환경 어댑터를 연결한다. 새 프레임워크/별도 실행기/컨테이너를 만들지 않는다.
- CIFAR10 32px/CIFAR-stem ResNet18/cut2(layer2 뒤128×16×16)/10clients×3000/기존 balanced Dirichletα.1 sample IDs/seed42/Adam.001,wd.0005/B128·partial56. Client/Server 초기모델은 기존 NA 초기화 계약과 대조한다.
- FedOptima 원본 AsyncClient/AsyncServerModel·counter TaskScheduler·FedAsync 집계·Aux local gradient·activation flow control을 재사용한다. 모델명과 cut 번호만 바꾸지 않고 동일 NA 모델을 연결하고 Aux128채널 입력을 맞춘다. Client/Aux optimizer 지속 정책은 원본을 따른다.
- 원본 `label_on_device=false` 지원 옵션으로 기존 NA처럼 SD와 labels를 Server에 보내 Server CE를 계산한다. 이 선택은 loss를 Client에서 계산해 logit gradient를 반환하는 원본 옵션과 구별해 기록한다.
- 단일 GPU 공유 프로세스에 Client별 독립 thread/CUDA stream과 Server stream. 초기모델 분할/데이터 RNG는 직렬 보호하고 실제 학습은 비동기다. F.3초+Aux/Client B/Adam 합.7초 목표,partial은56/128배로 가정한다.
- 실제 Mininet10개 독립UL/DL 링크:Fast8명100/100Mbps·Slow0/5 20/50Mbps·RTT10ms·loss/jitter0. 기존 seed42 keyed±10% 속도표를 같은 전역학습량 라운드 인덱스로 적용한다. 비동기 연결을 유지하면서 소유 HTB rate/ceil을 바꾸므로 NA의 drain 후 연결 재생성과는 다른 적용 시점이라는 한계를 기록한다. 원본 sleep limiter는 중복 적용하지 않는다.
- 30,000 visits마다 현재 global Client+Server를 CIFAR10 공식 Test10,000장에 평가한다. 평가 중 Client들은 독립 진행하므로 trigger와 실제 평가 시점 visits를 기록한다. 평균은 정답수로부터 Decimal 계산한다. 학습시작은 최초 모델배포 직전이며 초기모델/데이터/topology 준비는 별도 기록한다. 18,000초에 stop을 요청하고 진행 중 단일batch/통신 정리를 제한시간 안에 끝낸다. 정리비용은 별도 표기한다.
- 실제 TCP 원시 byte/Client visits·updates/Server 수신·선택SD·updates/집계/메모리/종료이유·최근10평균을 저장한다. FedOptima flow control로 전송하지 않은SD와 종료시 잔여SD는 별도로 세며 전량 Server 학습으로 표현하지 않는다.
- 원본과 신규 소스/설정 snapshot을 보존한다. 최종1개 묶음·전체최신5개 정책. 짧은 실제학습은 자체모델을 검증 후 폐기하며 GPU 회귀suite를 실행하지 않는다. 본학습 중 Python/YAML을 변경하지 않는다.

전송 안정화: 원본의 반복 ACT_CHECK가 느린 UL의 전송 완료 전에 SD를 계속 허용해 종료시 대기열이 남는 현상을 첫 실제학습에서 확인했다. 송신중/대기중 SD를 Client당1개 credit으로 제한하고 중복 허용에서는 해당SD 업로드를 생략하면서 Aux 학습은 진행한다. 이 유한 송신제어는 원본 코드와 다른 명시적 보완이며 업로드 생략/선택 표본수를 기록한다. optimizer/loss/집계 수식은 유지하지만 실제 학습 궤적이 원본 무제한 송신과 같다고 주장하지 않는다.

## 실행·완료 상태

최종 CPU379개/18.56초와 독립 수정 검토를 통과했다. 실제 GPU1/Mininet `smoke02`는2회 평가·63,712 local sample visits·Client별48~56updates·Server210updates·10명 모두 partial56×2회를 완료했다. 마지막 Test14.72%는 단기 실행 확인이며 수렴 지표가 아니다. peak allocated3.56GiB/reserved10.71GiB, 종료요청 뒤 정리/저장/자체모델검증까지6.086초였다. 각20방향 kernel rate readback, 동일 초기 Client/Server·분할 hash, 실제 TCP framed byte 송수신 일치, sender pending0/peak1, thread/네트워크 종료 및 자체checkpoint 검증 후 폐기를 확인했다. 기존 최종모델5개와 registry는 그대로 유지됐다. 두 번의 평가가 장기 메모리 안정성을 입증하지는 않는다.

첫 `smoke01`은 두 번의 평가·10명 partial까지 처리했지만 Slow0/5 송신 종료45초 제한에 걸렸다. 종료 후 소유 네트워크 closed/cleanup오류0·프로세스 종료·기존 모델 보존을 확인하고 최초 로그/source를 유지했다. 중복 허용20개에서SD20개가 쌓이는 CPU 재현과, credit 해제 직전 도착한 마지막 전송 허용을 잃는 race를 RED→GREEN으로 수정했다. 원본 optimizer/loss/집계 수식은 바꾸지 않았다. [복구 기록 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0932).

시작 당시 기록: **00:39 KST 본학습 PID248566 / 관리 PID248385**를 시작했다. 첫2개 평가에서 Test13.22→19.52%, Server209updates와 actual local64,224visits를 확인했다. 비동기 도착 순서는 seed만으로 bitwise 재현되지 않아 짧은 학습과 본학습의 초기 곡선이 같다고 가정하지 않는다. 최근10평균은10회 평가 이후부터 산출한다. 이 시작 확인은 당시 이력이며 최종 결과는 위 완료 결과를 따른다.

결과는 `src/results/20261105_fedoptima_matched/`에 보존한다. 본학습 중 활성 Python/YAML을 변경하지 않는다. 원본 실행기에 opt-in 경로만 추가했으며 실행 명령은 아래와 같다. 이미 시작한 경로에 재실행하면 덮어쓰지 않고 거부한다.

```bash
docker exec -w /workspace/HSFL/src \
  -e CUDA_VISIBLE_DEVICES=GPU-029a0a4c-92bf-adf8-8c9f-2b082a20dd50 \
  -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 \
  -e OPENBLAS_NUM_THREADS=2 \
  -e PYTHONPATH=/workspace/HSFL/src:/workspace/HSFL/src/reference_external/FedOptima:/workspace/HSFL/src/reference_external/FedOptima/.hsfl_deps \
  hsfl-keepalive python -u reference_external/FedOptima/run.py \
  --hsfl-experiment --hsfl-result-path results/20261105_fedoptima_matched/main
```

관리 프로세스는 실제 짧은 학습/최종 CPU 검사·source/산출물 hash를 확인한 뒤 fresh 본학습을 시작했다. 본학습이 끝나면 source/산출물 hash, 종료조건, 실제TCP byte, 네트워크closed, 최종checkpoint/latest5를 CPU로 감사하고 곡선PNG/PDF 및 완료 기록을 생성한다. GPU 추가 평가/회귀suite는 실행하지 않는다.

[현재 상태 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0933) · [본학습 로그 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0934) · [본학습 설정 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0935) · [라운드별 지표 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0936) · [짧은 학습 완료 감사 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0937) · [최종 CPU 로그 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0938) · [관리 코드/환경 기록 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0939).


## 자동 완료 기록

2026-11-05T05:39:53.584819+09:00 완료 감사. 종료 이유: `wall_time_limit`, 완료 평가 489회, 최근10평균 59.075%, 학습wall 18000.02959010005초. 최종 모델1개/전체최신5개·source/산출물hash·실제TCP byte·네트워크종료를 감사했다. [완료 감사 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0940)와 [곡선 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0941)을 따른다.
