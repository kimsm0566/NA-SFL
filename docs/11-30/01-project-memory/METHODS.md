# 방법·환경·시간·평가 계약

작성일: **2026-11-30, Asia/Seoul**. 수식은 해당 날짜 구현의 의미를 요약한다. 완전한 resolved 설정은 개별 bundle의 config/inputs/frozen source가 기준이다.

## 이름을 먼저 구분한다

| 이름 | 의미 |
|---|---|
| SplitFedV2 | 비교 대상 SFL baseline 이름. 아래 새 NA-SFL v2와 다르다 |
| 역사적 NA-SFLv2 | 11월 초 Aux/no-wait concat 계열 |
| NA-SFLv6 | Prototype+Random SD10%·DualBN·W2 누적의 역사적 계열 |
| Adaptive SD C/D, Phase D D0–D3 | Server Gradient가 있는 이전 계열의 전송률 제어 |
| NewD A0/A1/A2 | 11/24 기존D+Mix80 / NewD+Mix80 / NewD+Top100 |
| 새 NA-SFL v2 A0–A4 | **11/28 `nasfl_v2_20261128`**. Decoupled·새 C/D·MKD |
| A0 진단 | 위 새 v2 A0 R100 checkpoint를 사용한 11/29 별도 실험 |
| HASFL / HSFL / HAS-FL | 동일 논문이 아니다. HAS-FL 공개 width-scaled FL을 SFL HASFL로 부르지 않는다 |

표와 그래프에는 반드시 날짜 bundle 또는 전체 방법명을 함께 적는다. `C`, `D`, `A0`, `baseline`만으로 비교를 합치지 않는다.

## 최근 Aux·v2 공통 실험 환경

| 항목 | 값 |
|---|---|
| Dataset / 모델 | CIFAR10 / ResNet18 CIFAR stem / cut2 |
| SD / dtype | `[B,128,16,16]` / FP32 / sample당131072B |
| Client / samples / 분할 | 10명 / 각3000장 / capacity-balanced Dirichlet α=.1 |
| Seed / Batch / Local epoch | 42 / 128, 마지막56 / 1 (Client당24batch) |
| Optimizer | Adam .001, weight_decay .0005, 원래 betas/eps 유지 |
| Optimizer 수명 | Backbone FedAvg 후 reset, Local Aux/공유 Server 지속(진단에서는 reset 명시) |
| 모델 집계 | Backbone 표본가중 FedAvg, Aux 집계 없음, 공유 Server 집계 없음 |
| 계산 능력 가정 | Client 전원1.5TFLOPS / Server20TFLOPS |
| 느린 그룹 | C0–2: UL·DL 각각 Uniform[9,11]Mbps |
| 중간 그룹 | C3–6: 각각 Uniform[45,55]Mbps |
| 빠른 그룹 | C7–9: 각각 Uniform[90,110]Mbps |
| 변동 | Client·방향·round 독립, round 안에서는 고정, 모든 비교 방법에 같은 trace |
| 링크 자원 | 각Client 독립UL/DL. 전체가 공유하는 총 대역폭 제약은 없음 |

MLP128은 Flatten32768→Linear128→ReLU→Linear10, 4,195,722 parameters다. GAP/BN/Dropout을 임의로 추가하지 않았다. 작아진 FLOPs와 줄어든 parameter 수는 동의어가 아니다. Residual Aux와 Linear는 별도 ablation이다.

과거 VGG5/100명 network_heterogeneity는 일반UL75–80/DL360–380, 저속UL15–20/DL80–100Mbps이며 현재 표와 다르다. PipeSFL reference는 ResNet50/CIFAR100/64명/B32/230Mbps·별도지연그룹이다. Server5TFLOPS 제안은 최근 실험 기본값이 아니다.

## 이전 C/D: 시간 계수와 entropy 예산

이전 C는 완료시간 EMA의 최소값 Tref에 맞춰 `a_raw = a_previous*(Tref/T_i)^.5`로 갱신했다. 하한.1·round당변화.1·계수복구OFF 등의 가드가 있었다. 최종 완료시간을 선형으로 맞춘다는 보장은 없고, 전체계산·통신·Server순서·하한의 영향을 받는다.

이전 D0는 전체 Client의 불확실성 비율, D1은 Client별 `p(Hnorm>.5)`를 썼고 raw 예산에+.2, 최소.2, EMA.3, 변화폭.1, 복구가 있었다. D2는 Client별 매R Otsu, D3는 Client별 R1 Otsu를 고정했다. Otsu는256bin[0,1], 동점 최저center, 분리불가fallback.5였다. Threshold는 예산 통계이며 실제선택 cutoff와 다르다.

초기 E/F/G는 C와 D의 곱을 사용해 두 축이 함께 감소했다. 이후 `max(C,D0..D3)`를 비교했다. NewD는+.2와 D하한을 제거해 raw=p(Hnorm>.5), `d_next=clip(.7*d_applied+.3*raw,d_applied−.1,d_applied+.1)` 후[0,1] 제한으로 명시했다. C의.1 하한은 유지했으므로 MAX 최종비율도.1 아래로 못 갔다. 기존 hidden EMA와 NewD의 applied-state EMA를 혼동하지 않는다.

Mix80은 예산 안의80%를 entropy상위, 나머지를 미선택 pool에서 random으로 정했다. Top100은 entropy상위만 선택했다. 이 계열은 Aux가 detached SD로 학습되고 Backbone은 선택 SD의 Server Gradient로 학습했다. 원본 전체 방문 수와 Server 선택 수는 다르다.

## 새 v2의 학습 의존성

Client는 전체 batch `z=backbone(x)`, `a=aux(z)`의 CE로 Backbone+Aux를 업데이트한다. Aux 입력을 detach하지 않는다. MKD ON이면 직전R 정답 Server Teacher의 KD를 더한다. 선택 packet은 optimizer step 전에 독립 clone/detach한다. Server는 선택 SD로 CE(+정답 Aux Teacher KD)를 학습하고 입력SDGradient를 만들거나 반환하지 않는다.

MKD는 T=2, Aux→Server λ=.5, Server→Aux λ=.3, R3부터다. Top1 teacher가 GT와 맞는 샘플만 적용한다. Server response는 pre-step logits이며 post-update forward는 없다. S→A는 안정적인 sample ID로 R−1 CPU cache만 사용하고 현재R response는 현재 학습에 쓰지 않는다. 같은 ID여도 증강 view는 다를 수 있다. MKD OFF에서는 KD용 cache/logit 반환 비용도 없다.

R1–2 Full SD·CE·Monitoring/cache 생성, R3부터 제어/KD를 활성화한다. Backbone/Aux optimizer는 각각 한 번 step하며 중복 backward를 하지 않는다. No replay/compression/proxy-gradient/class balancing/test feedback.

## 새 C: Knowledge Deficit → Minimum → Slack

Random Monitoring SD의 같은 pre-step Aux/Server logits에서 `G_i=mean(max(CE_server−CE_aux,0))`와 ServerCE를 표본수 가중 평균한다. Teacher gating은 G에 적용하지 않는다. 두 지표 EMA=.3현재+.7이전. Missing이면 기존EMA 유지한다.

Minimum 초기1.0, 실제 하한 min(30,N)/N(3000장이면1%)다. R2 EMA를 초기 reference로 쓰고 R3–7 첫5R window, R7끝 판단→R8 적용이다. 이후5R마다 평가한다.

감소 후보는 Gap 상대개선≥5% 또는 절대G≤.05, CE 상대악화≤5%, 예상 Global Round Time 감소를 만족해야 한다. 5%p 감소한다. Trial에서 Gap 또는 CE가5% 넘게 증가하면 직전 수용minimum으로 복구하며 복구가 우선한다. 개별 후보와 eligible 전체의 공동 후보를 비교한다. 모든 부분집합을 완전 탐색하는 solver는 아니다.

Minimum vector로 target round time을 계산한다. 각Client+1%p 후보의 **공유 Server FCFS 전체** 시간을 재계산하고 target+1e−9초 이내이면 추가한다. 시간증가 최소·동점ClientID순, 최대100%까지다. `final=minimum+slack`. 미래 네트워크는 모르므로 현재 계획은 직전 관측 links, R1은 명목 links를 사용한다. 실제 네트워크와 예측오차를 기록한다.

`learning_efficiency=(reference_server_ce−current_ema_ce)/window_global_virtual_time`는 분석용이며 필수 Gate가 아니다. Test accuracy는 입력이 아니다. 유지 사유는 첫 실패조건이고, 관측기간 대기와 실제 Gate 실패를 구분한다.

## 새 D: 총 전송률이 아니라 선택 구성

**v2 D는 독립적인 총전송률을 제안하지 않는다.** C의 final budget을 Monitoring→Hard→Random Easy로 채운다.

Round count=clamp(round(final*N),min(30,N),N). Round예산을 실제 batch size 비례 Largest Remainder로 나눠 정확히 보존한다. Monitoring은 min(budget,max(30,ceil(.1*budget)))를 batch SD수 비례 배분하고 entropy와 무관하게 먼저 random 선택한다. 나머지중Hnorm>.5를내림차순우선,남으면Hnorm≤.5에서무작위선택한다. 무중복/별도Seed-Round-Client-Batch RNG다. Monitoring은 추가전송이 아니라 예산안이다.

Entropy는 T=1 softmax에서 `−sum(p log p)/log(10)`다. KD temperature를 사용하지 않는다. 선택수=Monitoring+Hard+RandomEasy. A2는 Monitoring 뒤 전체 미선택 pool에서 Random이므로 `random_easy_samples` 필드라도 high-H가 포함될 수 있다.

## 시계·큐·idle

실제 CUDA 학습으로 파라미터를 바꾸되 Virtual Training Time은 FLOPs/FLOPS·bytes/Mbps 이벤트 시계다. 실제 GPU wall이 가상시계를 밀지 않는다. 네트워크도 동일 가상시계로 계산한다. Server는 단일 FCFS computing resource이며 동시13batch 처리 장치가 아니다.

v2 Local은 현재 응답을 기다리지 않고 다음batch로 간다. 각Client UL은직렬packet queue, DL독립, Localcompute/communication 중첩. Round는 모든 Local/Server/필요응답 drain뒤 모델upload+FedAvg+broadcast1회로 종료한다. Gradient download는0. Baseline은 원래 coupled의 응답 후 backward 의존성을 유지한다.

Time모델에는 선택 SD/label/ID/flag/header, Auxlogit 또는MonitoringCE, 필요한 Serverlogit, 모델교환이 포함된다. Server input-gradient 제거는 첫Conv들의41,943,040FLOPs/sample 근사차감이다. CE/KD/entropy/selection 근사도 명시했으며 실제 CUDA kernel 총연산량 측정은 아니다. 이전 모델도 Client backward를 full batch로 이미 과금했으므로 추가 full backward를 중복과금하지 않았다.

| 지표 | 정의와 주의 |
|---|---|
| Client idle | Client완료→training drain까지. 집계 제외. Local compute blockage와다름 |
| Upload queue wait | packet 준비→UL송신시작. 합계/24는packet평균이며wall idle이아님 |
| Server queue wait | SD도착→Server시작. compute/download와분리 |
| 평균 대기작업수 | queue depth의시간적분/관측구간. 최대큐와다름 |
| Queue nonempty fraction | 대기job이1개이상인시간/관측구간 |
| Server utilization | 해당보고서의 분모를 확인. v2는 aggregation포함global round |
| wall vs virtual | wall은 실제 소요시간, virtual은 가정된 시스템 시간. 더하거나 섞지않음 |

중첩 구간 합을 round time처럼 그리지 않는다. 평가·그림·checkpoint 비용은 virtual training/TTA에서 제외한다. Frozen Backbone 진단은 end-to-end 통신 실험이 아니므로 정식TTA와 비교하지 않는다.

## 평가 프로토콜의 버전

Client별Test는 class k의 train수 `n_ik/sum_j(n_jk)`에 비례한 Largest Remainder로 seed당한번고정한다. Test10000장중복없고 모든방법/round가공유한다. 전체정답/전체샘플의micro 집계를사용한다.

11/24–27 EE primary: post-FedAvg GlobalBackbone+해당Client LocalAux, Hnorm≤.5 local/>.5 Server. FullServer/LocalOnly/Offload/AcceptedLocal/RoutedServer는함께저장한다. `EE=(1−q)*AcceptedLocal+q*RoutedServer`,빈경로null. PersonalizedAux는그Client의분포를반영한Test부분집합에서평가하므로공유Server의global분류와동일조건이아니다.

11/28 새v2 primary: GlobalBackbone+Server로전체Test분류하는 Full-Server. Aux는최종추론에쓰지않고Local/EE는진단만한다. TTA50/60/65/70/75/80 first-hit와Stable3(연속3R 구간의첫round누적시간,확인round별도)다. 미도달은NR. Test결과로controller를조절하지않는다.
