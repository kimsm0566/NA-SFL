# v7 실제 학습 중 Con–SD CE / Proto CE Gradient 진단

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


작성일: 2026-11-07 (Asia/Seoul).

수정일: 2026-11-07 15:49 KST — 두 조건 완료·원시720group 재검증 결과 추가.

## 최종 결과

GPU1에서15:09~15:48 KST에 λ.1/.5 각10round·총20round를 정상 종료했다. Round2/5/10 각각120group씩 두 조건720group을 실제 학습중 측정했고, supervisor는 종료됐다. 각57개 native artifact·177개 source snapshot SHA와 원시 gradient를 재확인했다. 두 조건의 Client gradient분해 최대상대오차7.86e-7/9.12e-7, cut분해5.32e-8/5.23e-8이었다. 자체진단모델은 검증폐기됐으며 GPU0canonical166·이전175source는 불변이다. [완료재검증 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1102).

| λ | 실제round | Con↔SD CE 평균cos | 음수비율 | 가중Con/SD CE norm중앙값 | Con↔ProtoCE 평균cos | 음수비율 | 가중Con/ProtoCE norm중앙값 |
|---|---:|---:|---:|---:|---:|---:|---:|
| .1 | 2 | +.221 | 10.83% | 2.82% | +.143 | 23.33% | 12.93% |
| .1 | 5 | +.201 | 14.17% | 3.00% | +.122 | 25.00% | 19.42% |
| .1 | 10 | +.202 | 17.50% | 2.87% | +.185 | 10.83% | 28.86% |
| .5 | 2 | +.251 | 14.17% | 14.08% | +.182 | 16.67% | 63.64% |
| .5 | 5 | +.308 | 7.50% | 22.91% | +.191 | 21.67% | 152.62% |
| .5 | 10 | +.358 | 5.00% | 26.81% | +.185 | 19.17% | 201.79% |

각 norm은 실제 계수 `.8 SD CE / .2 ProtoCE / .02 MSE / λ Con`을 반영한 동일Client파라미터의2batch평균이다. Norm비율의중앙값은 norm각각의중앙값끼리 나눈값과 다르다. 방향 cos는 같은group에서 계산한 뒤 평균했다.

λ.5는 SDCE와의 평균cos가+.251→+.358로 더 높아지고 음수비율도14.17→5%로 줄었지만, 이번진단10round 최종정확도는35.80%(λ.1은44.48%)로 낮았다. 마지막5R평균은각31.070/37.344%, 최고정확도는각35.80/44.48%였다. 이 계측 실행의 학습~평가wall은1159.803/1159.026초다. 추가VJP와 실제FCFS순서의 영향을 포함하므로 과거정확도/시간의 정확재현이나 TTA효과로 표현하지 않는다.

Con/ProtoCE norm비율은λ.5에서63.64→201.79%까지 커졌다. 이는.2가중ProtoCE항과의비교이고, 같은시점Con/SDCE는26.81%, 전체분류CE합 대비는24.80%였다. 큰Con이 본래목표와 약하게정렬된 방향성분을 더크게 주입한다는 해석과 일치하지만, 그자체가 일반화저하의 인과증명은 아니다. 평균cos+.12~+.36은 강한일치와도 구분한다.

전체parameter평균에 가려진 층 차이도 있다. Round10에서 Con–SDCE의 cut근처 마지막Conv 평균cos는λ.1/.5가+.050/+.058, 음수24.17/23.33%였다. Con–ProtoCE는+.058/+.057, 음수24.17/31.67%였다. Fast/Slow와첫Conv/마지막Conv 통계는 [전체summary — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1103)에 있다.

초기MSE도20R고정진단과 다르게 나타났다. λ.5의R2/5/10 MSE–Con 평균cos는−.043/−.035/−.036이고 음수45.00/45.83/49.17%였다. 다만 가중MSE norm은 전체분류CE의중앙값.70/.56/.45%, MSE가Con방향의10%이상을상쇄한group은전조건720개중0개였다. 이전20R의.08~.09%를초기전체에일반화하지않는다. 지금도 강한MSE–Con상쇄가주원인이라는 근거는약하다.

본측정은Adam직전 objective gradient이며 momentum/2차모멘트/weightdecay가반영된실제Adam delta방향과구분한다. 특징다양성감소, Anchor품질저하, 일반화저하의인과기여도는 이번실험에서측정하지않았다.

[실제 학습 중 Gradient 비교 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1104)

[그룹CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1105) · [요약CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1106). 아래 실행시작과첫R2기록은 이력이다.

사용자 요청은 λ를 더 탐색하기 전에 Round2·5·10에서 Local Contrastive와 실제 SD 분류 CE, Prototype 분류 CE의 관계를 같은 Client 파라미터에서 확인하는 것이다. 앞선 [20round 고정 모델 진단](../05-v7-gradient-conflict/README.md)은 초기 학습 궤적을 측정한 결과가 아니므로 새로운 실제 학습 진단을 분리했다. 방향 일치가 일반화 개선을 보장한다는 해석은 하지 않는다.

## 실행 범위와 현재 상태

15:09 KST GPU1에서 시작했다. Supervisor441072, 첫 child441079다. [현재 status — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1107)를 우선한다. 실행 시작은 전체10round나 모든 진단 완료를 뜻하지 않는다.

15:14 KST 첫 λ.1의 실제Round2 측정120group/전체10명·30,000방문을 확인했다. 기존native Con/Server gradient norm 및Client version과 대조했고, 실제Server Job버전240..479가 모두한번씩 대응했다. Client gradient분해 최대상대오차6.99×10^-7, cut분해5.32×10^-8이었다. [첫R2 검증 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1108).

| λ.1·실제Round2 | 평균cosine | 음수group | 가중Con norm / 해당CE norm 중앙값 |
|---|---:|---:|---:|
| Con ↔ SD CE | +.2213 | 10.83% | 2.823% |
| Con ↔ Proto CE | +.1427 | 23.33% | 12.926% |

SD CE와Proto CE는 기존.8/.2 가중치를 반영했다. 이 단일Round2에서는 평균은양수지만 일부group에서반대방향이고 Proto CE쪽의 음수비율이더높다. Round5/10·λ.5는아직진행중이며 이초기값만으로 성능저하원인/일반화효과를 확정하지 않는다.

| 순서 | 실제 학습 | Con 적용 | 진단 round |
|---|---|---|---|
| 1 | 기존 λ=.1 · fresh10round | Round2부터 | 2·5·10 |
| 2 | 기존 λ=.5 · fresh10round | Round2부터 | 2·5·10 |

이전 두 값을 비교 사례로 유지하며 새 λ 탐색을 하지 않는다. 원래v6 Proto+RandomSD10%·W2/DualBN·SD.8+Proto.2·MSEβ.1/실효계수.02·τ.1, seed42·10×3000·Dirichletα.1·B128/last56·Adam.001/wd.0005·ClientF.3/B.6·실제Mininet Fast100/100·Slow0·5UL20/DL50·RTT10·round별±10%를 유지한다. 두 조건을 모두10round까지 실행한 뒤 종료하며100round는 실행하지 않는다. 각 조건 목표는3round×120group=360개, 두 조건 총720개 분리 측정이다.

GPU0 활성canonical166개와 과거175개 실행사본은 보존한다. 소스는 새 `src/results/20261107_v7_online_loss_diagnostics/launch_source/`의177개를 사용한다. 기존5개 runtime파일에 선택적 hook과 진단전용 모델 폐기 분기를 추가했고, observer/test2파일을 추가했다.

## 같은 파라미터와 실제 그래프를 비교하는 방법

1. Server가 실제 Job의 SD/Proto Forward를 마치면, 그때의 모델 버전에서 `.8SD CE`, `.2Proto CE`, `.02MSE` 각각의 cut gradient를 `autograd.grad(retain_graph=True)`로 구한다. 추가 Forward/BN갱신/Optimizer Step은 없다. 이후 원래 total.backward와 단 한 번의 Server Adam을 그대로 수행한다.
2. 원래 gradient 응답이 도착하면 Client는 보유 중인 원래 Forward 그래프에서 위 component gradient를 VJP한다. Hybrid는 실제 selectedSD와 전체batch Proto의 두 branch를 모두 연결한다. 두 Job을 실제1/group_size로 평균하며, Client parameter/version은 두 Forward부터 측정·기존 backward까지 같다.
3. 기존 group-mean LocalCon gradient에 실제λ를 곱한 뒤, Client Adam 직전에 full Client parameter space에서 pairwise cosine/norm을 기록한다. 진단 VJP는 기존`.grad`를 변경하지 않아야 하며, 이후 원래 Con 추가와 Client Adam은 그대로 진행한다.
4. 구성 gradient 합이 실제 TCP로 받은 cut gradient 및 실제 Client의 Server-gradient `.grad`와 각각 상대 오차5e-5 이내로 일치해야 한다. 모든 target group에서 검사하고, 다른 조건의 모델/시점 gradient를 섞지 않는다.

추가 진단 cut gradient는 Job ID별 process-local mailbox를 통해서만 연결한다. CUDA event wait와 record_stream으로 Server→Client stream 의존성과 allocator lifetime을 보장한다. 원래 SD/gradient/FedAvg 모델의 실제 Mininet TCP payload는 바꾸지 않는다. mailbox는 Client W2/10명으로 최대20개 제출에 의해 제한되고, round 종료 시 남은 component/group은0이어야 한다.

추가 VJP 연산은 실제 준비 시점과 FCFS 실현 순서/학습시간에 영향을 줄 수 있다. FCFS 처리 정책·loss·업데이트 횟수는 유지하지만 과거 실행의 정확한 재생이나 TTA 비교로 사용하지 않는다. 진단 학습이 저장하는 자체 최종 모델은 finite/hash 확인 후 폐기하며 기존 checkpoint registry에 등록하지 않는다. 기존20round 모델과 원시 결과를 보존한다.

## 검증과 산출물

- 신규 제어 검사는 RED4실패→GREEN, 기존 검사와 합쳐63개 통과. 모델 없는 전송/집계까지151개 통과. CPU 모델/회귀GPU suite는 실행하지 않았다.
- 독립 read-only 검토에서 그래프 lifetime·Hybrid 순서·group평균·stream ownership·retention·순차관리/실패후중단에 차단 문제 없음. 실제 CUDA correctness는 첫 target round부터 수치 guard로 확인한다.
- [사전 확인 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1109), [검토 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1110), [계획](PLAN.md).

각 run의 `loss_gradient_diagnostics.jsonl`에 실제 측정행이 즉시 추가된다. Con↔SDCE/ProtoCE/합CE/전체Server/MSE, SDCE↔ProtoCE cosine과 실제 가중 norm·ratio·signed projection, Fast/Slow·Client ID·첫/마지막Conv cosine·각 Job의Server버전·동일Client버전·Anchor버전·decomposition오차를 기록한다. 서버 버전은 Job마다 달라도 Client group의 파라미터는 같다는 점을 구분한다.

조건 완료 후 native10round/steps/초기값/데이터/분할/속도prefix·177source/artifact SHA·실제360group·모든stream/네트워크drain·자체모델폐기를 감사하고 다음 조건으로 넘어간다. 실패하면 이후 조건은 실행하지 않는다. 결과 `gradient_groups.csv/json`, `gradient_summary.csv/json`과 `online_gradient_comparison.png/pdf`는 완료 조건마다 생성된다. summary는 round별 전체/Fast/Slow를 구분하고 개별Client/층의 원시행은 남긴다.

## 실행 명령

```bash
docker exec -d -w /workspace/HSFL/src/results/20261107_v7_online_loss_diagnostics \
  -e CUDA_VISIBLE_DEVICES=GPU-029a0a4c-92bf-adf8-8c9f-2b082a20dd50 \
  -e OMP_NUM_THREADS=2 -e NA_SFL_CONTAINER_NAME=hsfl-keepalive \
  hsfl-keepalive python -u supervise.py
```

[설정 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1111) · [순차 실행기 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1112) · [집계 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1113). 기존 출력 경로/로그는 덮어쓰지 않는다.
