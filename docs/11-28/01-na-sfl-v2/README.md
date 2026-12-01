# NA-SFL v2 — Decoupled Learning / Knowledge Deficit / Slack / Mutual KD

## 2026-11-29 완료 결과

클라이언트별 대기 분석을 `client_wait_analysis_20261129/`에 추가했다. 100R×10Client의 idle/패킷당UL큐대기/패킷당서버큐대기 그래프, C minimum/slack/final, D Monitoring/Hard/Random 구성의 PNG/PDF와 마지막20R Client별·그룹별 CSV다. 재생성 소스는 `src/analysis/client_wait_review_20261129.py`이며 컨테이너에서 실행한다. C/D 별도 비율 그림은 `src/analysis/budget_rates_review_20261129.py`로 재생성한다. 11/30 코드 내용 변경 없이 문서 밖으로 옮겼다. 원시 지표와 학습 source는 수정하지 않았다. Idle은 Client 완료부터 training drain까지(집계 제외), 큐 평균은 기존 패킷 대기 합/24다. 큐 대기는 비차단 Local 학습의 정지시간이 아니며 세 시간을 합산하지 않는다. 마지막20R A0→A2에서 medium/fast idle269.41/300.97→196.59/228.16초, slow 패킷당UL큐152.80→117.25초로 감소했다. A3는medium/fast idle199.59/231.16초로 A2보다 개선되지 않았다. A4는182.37/213.95초지만 MKD와 예산 궤적도 달라 D 단독 효과가 아니다. A3 마지막20R slow 구성은 전체Local의 Monitoring7.772%+Hard0.072%+RandomEasy69.873%=77.717%다. C의 시간 완화 동작은 확인되나 완전한 완료시간 정렬은 아니다. D의 Hard 후보는 후반 매우 적고, 선택 규칙 준수와 학습 이득은 구분해야 한다.

GPU0에서 SplitFed 및 V2-A0–A4 각100R, 총600R를 11/29 08:15:39KST 완료했다. 1800만 원본 학습 visits·600만 Test 예측, 6개 원시 감사 및 최종 checkpoint 재평가 PASS다. 181개 표·그림 SHA를 재확인했다. 추가 학습·추론·재개는 수행하지 않았다. 아래 시작 기록은 과거 이력이다.

|방법|최종 Full-Server %|마지막10R 평균 %|최고 %|누적 가상초|SD GB|
|---|---:|---:|---:|---:|---:|
|SplitFed|65.28|63.473|70.26|66233.68|393.216|
|V2-A0 Full|46.06|53.864|61.81|33769.03|393.216|
|V2-A1 Full+MKD|44.01|52.973|60.59|33778.39|393.216|
|V2-A2 C+Random|43.36|53.399|62.31|28768.89|373.728|
|V2-A3 C+D|44.04|52.465|59.95|28879.02|374.102|
|V2-A4 C+D+MKD|41.32|50.606|59.44|28686.32|373.363|

A4는 SplitFed보다 가상시간 56.69% 감소하지만 마지막10R Full-Server 정확도는 12.867%p 낮다. 60% first-hit TTA는 SplitFed19271.81초, A0 22226.39초, A1 26712.19초, A2 22967.77초이며 A3/A4는 미도달이다. 60% Stable3는 SplitFed만35083.92초에 도달했다. 70% first-hit도 SplitFed만60232.83초에 도달했고 70% Stable3 및75/80%는 전부 미도달이다. 낮은 목표50%에서는 일부 v2 TTA가 개선되지만, 목표60% 이상에서 학습 가속을 달성했다고 볼 수 없다.

전체 SD를 동일하게 보내는 A0도 성능이 낮으므로 전송량 감소만이 원인은 아니다. LocalOnly 최종 A0/A2/A3=87.82%, A1=88.20%, A4=88.18%다. A0/A2/A3의 100개 LocalOnly 정확도는 모두 exact다. Client 독립학습과 Server/Global Backbone 사이 표현 정렬 문제는 가능한 설명이지만 현재 기록만으로 원인 확정은 불가하다. MKD는 Full 환경 A1−A0 last10 −0.891%p, 제한 환경 A4−A3 −1.859%p로 이번 seed에서 개선하지 못했다. Local/EE는 진단 지표이며 주 성능의 대체 지표로 해석하지 않는다.

Slack은 중간/빠른 Client의 R100 실제 예산을 모두100%로 채웠다. A4 저속 그룹은 R100 minimum65%+slack3%p=final68%, 마지막20R 실제 전송 평균72.667%다. A4 감소68회·복구11회(Client별 판단 수)로 controller 작동을 확인했다. A0 대비 A4 SD는 약5.05% 감소, 가상시간은15.05% 감소했다. 마지막20R 평균 Client idle은 A0 203.34초→A4 142.15초지만 A4 서버 이용률은 약0.868%로 지속적인 서버 연산 큐 병목 환경은 아니다. 단일seed42 결과다.

산출: `src/results/20261128_nasfl_v2_gpu0/main/comparison/`의 summary.csv·tta.csv·라운드/시간 정확도 그래프. 각방법 폴더의 figures/에 명세10종 그림, standard_plots/에 표준4종 그림, round_metrics.csv·client_metrics.csv·controller_decisions.csv·paired Test logits·checkpoint가 있다. 완료 권위는 status.json/completion_review.json, 재집계는 result_review_20261129/review.json이다.

**2026-11-28 22:57:41KST 본학습 시작 확인:** 새 `20261128_nasfl_v2_gpu0/status.running/main_SplitFed`·관리3809/child4170·GPU0다. 제어11/CUDA3 **14검사 PASS**, 6조건 각3R×2batch smoke **18R/360Jobs/46080원본visits/180000Test(150000paired)**·기존partition/증강입력SHA/FCFS/예산·Monitoring가중gap/평가카운터 감사 PASS. 6checkpoint load 재평가에서정수exact·logits/entropy오차0. 동등조건 A0–A3·A1–A4각3R 및A0–A2warmup2R의총8개예측재현exact. 181표·그림SHA·공통초기Backbone/Server/10Aux exact·source218/input동결/기존7471파일보호·startup_review PASS다. SplitFed→A0→A1→A2→A3→A4 각fresh100R/총600R진행이며 **전체완료가 아니다**. 활성동결수정·중복·자동재시도/재개·추가seed/예정외후속학습금지. 진행은새status,원시검증은startup_review/각audit/checkpoint_replay를따른다.

## 승인 범위와 현재 상태

2026-11-28 사용자 Implementation Specification에 따라 별도 `src/nasfl_v2_20261128/` 모드로 구현했다. 역사적인 NA-SFLv2 파일들과 이름 충돌을 피하기 위한 날짜 namespace다. 원래 source/input/모델/결과를 변경하지 않는다. 새 권위는 `src/results/20261128_nasfl_v2_gpu0/status.json`이다. **구현 및 검증 진행 기록이며 600R 완료를 뜻하지 않는다.**

GPU0 A5000/UUID `GPU-7d535c37-129f-638e-71e0-06eeae4751f5`에서 SplitFed 및 V2-A0/A1/A2/A3/A4 각fresh100R를 순차 실행한다. 새 framing·추가 연산 항목이 이전 시간 모델과 달라 기존 Full-SD 결과를 직접 재사용하지 않고 SplitFed도 동일 비용 기준으로 새 학습한다. 총600R·1800만 원본visits이며 단일seed42다. 자동재시도/학습재개/추가seed/후속실험 없음. 모든 CPU제어/CUDA학습·평가/6조건smoke/감사/checkpoint재현/합본보고가 통과한 경우에만 본학습한다.

## 재사용과 변경 파일

동결 upstream은 `20261126_mlp128_train005_gpu0/source`의 **202개 파일 전부 바이트 동일**하게 복사했다. 새16파일 추가(source218). 기존7471개 파일을 보호목록에 넣었다.

|새 파일|역할|
|---|---|
|config.py / prepare.py|6조건·기본값·환경/보호SHA 동결|
|learning.py|전배치 Aux CE/지연KD, detached snapshot Packet, 공유Server CE/KD·pre-step Monitoring|
|kd.py|정답Teacher만 KL/T=2, 정확히직전round CPU cache·last response wins|
|selection.py|Round→Batch largest remainder·Monitoring→Hard→RandomEasy·별도Torch RNG|
|events.py|비차단Local/UL/DL·단일FCFS·대역폭 기반예측/Slack·집계|
|cost.py|추가연산/메타데이터/서버InputGrad제거 근사|
|controller.py|모니터링가중EMA·5RTrial/복구·개별/공동시간후보|
|evaluation.py|FullServer primary·Client별LocalOnly/EE 진단·class/paired logits|
|train.py|기존Dataset/Backbone/Adam/FedAvg와새이벤트 callback 연결|
|tests.py / audit.py|14개 CPU/CUDA기능검사·실제원시/시간/입력/계수/평가감사|
|replay.py|최종checkpoint 새프로세스 load후세평가/전체Test logits 재현|
|report.py / launch.py|10개필수그림+4표준그림/TTA·6방법합본·gate/진행관리|

재사용 파일: `phase1_difficulty/train.py`의 config/build_owner, `utils/na_sfl_train.py`의 NASFLTrainer/데이터증강/FedAvg, `utils/sflv2.py`의 optimizer/FP32설정/원래SplitFed begin-process-complete, `phase25_selective/client.py`의 MLP128 독립초기화·지속AuxAdam, `lightweight_aux/architectures.py`, `data/na_sfl_data.py`의 capacity-balanced Dirichlet, `data/data.py`의 stable IDs/평가Loader, 기존 `early_exit_d/launch.py`의 strictGPU0/preserve/30분 durable-round watchdog. 기존동기 virtual reference_engine은 새비차단인과구조와맞지않아 **재사용하지 않는다**.

## 고정 환경 및 설정

CIFAR10/ResNet18 CIFAR stem/cut2/MLP128 Flatten32768→128/ReLU→10·10명×3000/α=.1/seed42/B128-last56/1localepoch/100R. Backbone/Server 초기값·10Aux RNG namespace·train/Testpartition·100R networktrace는 기존MLP128과 동일하다. Client1.5TFLOPS·Server는 명세 미기재이므로 기존20TFLOPS를 유지한다. UL/DL 각기9–11/45–55/90–110Mbps(3/4/3명),client/방향/round별독립. 원래 client/server Adam·LR·WD 및optimizer수명을 그대로 따른다: Backbone Adam은라운드FedAvg후reset, Aux/Server Adam지속, AuxFedAvg없음. 원래schedule설정도원config에보존한다.

각조건 설정은 새bundle `inputs/{SplitFed,V2-A0,V2-A1,V2-A2,V2-A3,V2-A4}.json`, 공통 `inputs/v2.json`, `system.json`. 실제optimizer 등최종resolved값은각run `config.json`에저장한다.

|방법|Server SD Gradient|Budget|Selection|MKD|
|---|---|---|---|---|
|SplitFed|반환|Full|전체|OFF|
|V2-A0|없음|Full|전체|OFF|
|V2-A1|없음|Full|전체|ON|
|V2-A2|없음|C+Slack|Monitoring+Random remainder|OFF|
|V2-A3|없음|C+Slack|Monitoring+Hard+RandomEasy|OFF|
|V2-A4|없음|C+Slack|Monitoring+Hard+RandomEasy|ON|

SplitFed에는 Auxiliary가 없으므로 LocalOnly/EE는null(비적용),primary는FullServer다. A0/A1은전체선택이므로전체중Monitoring을정하고나머지를Hard/Easy로나누어로그만기록한다. A2의`random_easy_samples`는명세의Random remainder이며H>.5도포함할수있다(필드명유지·그림명시). 어느방법도추가Monitoring전송이없다.

## 학습과 MKD

Client의 `aux(model(images))`에서 SD를detach하지 않는다. 전체CE와이전R캐시의정답Teacher KD를합쳐 **한번backward 후Backbone/Aux각한번step**한다. 선택SD/현재Auxlogits/labels/IDs/Monitoringmask는step이전에독립clone·detach한다. Server는선택SD만meanCE+정답AuxTeacher KD로학습하고SD입력requires_grad=False,cutGradient계산/반환없음. 반환Teacher는pre-step logits이며post-step forward없음.

MKD T=2/lambdaA2S.5/lambdaS2A.3/R3부터. R1R2Full+CE+Monitoring이며MKD방법은R1부터Serverlogit을반환해다음R캐시를만든다. MKD OFF는logit응답/캐시비용0,Monitoring용AuxCE(float32 scalar)를별도전달한다. current cache를현재학습에서읽지않고,ID+정확히R−1으로lookup한previouscache만사용한다. CPU기본/라운드종료rotate/오래된항목폐기·정답Gating전hit와실제KD비율분리. 이전augmentation의Teacher를현재augmentation에적용하는지연KD특성을그대로기록한다.

## C·D의 명세 해석

Monitoring은entropy와무관한별도Seed42/Round/Client/Batch Torch Generator로먼저표본을뽑는다. G=mean(relu(ServerCE−AuxCE))·두CE는해당packet의step전logits. Monitoring수 가중평균·G에는Teacher gating없음. 첫유효관측으로EMA초기화/.3현재+.7이전/누락시유지. 기존C10%하한은없고min(30,N)/N만하한이다.

명세에초기Reference선택/Trial수용후시점이완전히정의되어있지않아다음정책을기록한다. **Warmup R2 EMA를초기Reference**,첫window R3–7,첫판단R7끝→R8계획이다. 이후5R동안minimum고정후평가한다. Trial에서G/CE가5%초과악화하면이전수용minimum복구를최우선하고,안전하면현minimum수용후다음후보가능. Gap5%감소또는G<=.05 및CE5%이내안전조건과global시간개선조건을모두사용한다. 개별감소후보와여러eligible Client공동감소후보를평가하고가장시간을줄이는후보·동점ID순으로결정한다. 참고값은window끝에갱신하며learning efficiency분모는그window의global virtual round+aggregation합이다. NoTestfeedback.

Minimum벡터를예측해target을정하고.01단위Slack후보모두를globalFCFS포함재시뮬레이션한다. 증가시간최소/동점CID순·target+1e−9이내후보만반복수용한다. SD총량최소화목적없음. 예측은R1명목10/50/100,이후직전관측links만사용한다. 현재R의실제trace는계획확정뒤에읽는다. Controller의R끝감소후보는현재까지관측한links/지난Teacher비율을사용한다. 미래oracle없음. KD적용개수는예측에서는이전관측fraction,실제시간에서는해당batch의실제정답Teacher개수라서예측오차가날수있다.

Round SD수는Python round(ties-to-even)·[min(30,N),N],Batch별largest-remainder/동점BatchID. Monitoring수=max(30,ceil(.1*SD수))를각Batch SD수비례배분한다. 매batch ceil누적으로예산초과하지않고0개Batch도Local전체학습은진행한다. HighH>.5내림차순동점원index,남으면LowH<=.5중무작위다. Selection RNG는전역학습RNG를변경하지않는다.

## 시간 모델·기존과의 차이

새engine은현재Local forward완료때packet준비와Local backward를시작하고,다음batch시각은Local계산완료에만의존한다. 각UL은직렬/서버단일FCFS/DL방향별독립,Local연산과통신중첩이다. CUDA실제작업은한GPU에서event순callback으로실행하되실제초로가상시계를진행하지않는다. Server업데이트순서는수신완료시각/CID/BatchID FCFS다. 모든Local/Server/필요응답이끝난후모델upload→FedAvg→broadcast를한번계산한다. 시작broadcast를중복과금하지않는다. 평가/파일/그림시간은virtualTTA제외·wall별도다.

FP32 SD131072B/sample·logits40B/sample. 모든방법에labels int64 8B+stableID8B+Monitoring flag1B/sample+header24B를적용한다. v2MKD ON에는Auxlogits40B,OFF에는Monitoring용AuxCE4B/sample(선택packet전체에예약)이추가된다. MKD응답은40B logits+8B ID/sample+24B header,SplitFed응답은131072Bgradient+8B ID/sample+24B header다. v2gradient bytes는0이다. TCP/IP·패킷분할/재전송은시뮬레이션하지않는다.

모델forward FLOPs와backward=2×forward/Adam14ops는기존계수. 서버SD입력gradient제거는meta-autograd구조검사에서`features.layer3.0.conv1`37,748,736 및`downsample.0`4,194,304,합**41,943,040FLOPs/sample**(첫Conv입력gradient MAC근사)을차감한다. 나머지역전파는유지하며정확한CUDA커널연산량측정은아니다. CE12NC(앞8NC/뒤4NC),entropy8NC,selection ceil(Nlog2N),KD24NC/실제유효Teacher수,Monitoring scalar4M,선택AuxCE앞8MC를명시적으로추가했다. RNG/메모리copy·autograd/runtime/augmentation CPU시간은기존과같이제외한다.

명세의“기존ClientBackward는선택SD만과금”과달리기존프로파일은이미B전체에2×forward를과금했다. 실제미전송cutgradient가0인것과FLOPs모델을구분해야하므로,기존fullB비용을임의로늘리지않고실제loss경로만전배치Aux로변경했다. 이전SplitFed시간은이추가framing/CE비용과다르므로새baseline으로공통기준을맞춘다.

## 평가·산출

라운드후globalBackbone+현재공유Server로전체10000장FullServer primary. 동일고정Testownership으로LocalAux micro/EE(.5)진단도기록한다. Client/Client×class정수카운터와매RTest두logits/entropy/ID를보존한다. Test는컨트롤러입력없음. FullServer50/60/65/70/75/80 first와Stable3(firstwindow시각/confirmation별도),NR은빈값이다.

각run `round_metrics.csv`, `client_metrics.csv`, `controller_decisions.csv`(C조건), `test_client_accuracy.csv`, `test_class_accuracy.csv`, `rounds/NNN/events.json`, `selection.npz`, `monitoring.json`, `controller.json`, `test_predictions/roundNNN.npz`, `final_inference_checkpoint.pt`, `checkpoint_replay/review.json`, `audit.json`. event JSON에는pre-step monitor양쪽CE/원ID도저장해weightedgap을독립재계산한다. client idle은training drain종료까지동기화대기,serverutil분모는aggregation포함global시간이다. Resource구간은중첩되므로단순합산roundbar를쓰지않는다.

각run `figures/`에명세10그림PNG/PDF·TTA CSV, `standard_plots/`에primary정확도round/time·대표timeline·최대대기큐스냅샷과SHAmanifest. group `comparison/`은6방법합본·summary/tta/allround CSV. SplitFedLocal/EE는NA. main summary는final/last10/bestFullServer·finalLocal/EE·총virtual/SD/gradient·TTA60/70/75 first/Stable3를제공한다.

## 검증과 실행 명령

제어11검사통과(예산/불완전Batch·비차단/UL직렬·단일FCFS·Gradient바이트0·coupledbaseline·미래trace비참조·Slack전체시간경계·windowR3–7·공동감소/유지/복구우선/최소예산/누락EMA). CUDA3검사는실제Aux→Backbonegradient/미전송전체CE·serverdetach/정답TeacherKD와zeroTeacher·monitor선택/전역RNG불변·직전cache/독립3평가fixture를검사한다. 각6조건3R×2batch smoke의실제원시를기존동일seed입력/augmentation SHA와대조하고FCFS/전송/모니터링가중gap·평가카운터를감사한다. 모든최종checkpoint는새GPU프로세스에서Test재현검사한다. 추가모델튜닝없음.

컨테이너`hsfl-keepalive`,cwd새bundle/source,`CUDA_VISIBLE_DEVICES=GPU-7d535c37-129f-638e-71e0-06eeae4751f5`,`PYTHONPATH=동일source`가필요하다. 준비는canonical cwd `/workspace/HSFL/src`에서`python -m nasfl_v2_20261128.prepare`(동일경로존재시거부). 실행은동결cwd에서`python -u nasfl_v2_20261128/launch.py`. 단일조건재현명령은`python -u nasfl_v2_20261128/train.py --method V2-A4 --rounds 100 --output <새출력경로>`이며source/input관리gate를거쳐야한다. 기존관리자와동시실행하지않는다.

추가하지않은항목: AuxFedAvg/replay/compression/gradientprediction/classbalance/추가gaploss/Test기반예산/총SD최소화. controllerreference·cost근사·baseline재실행·warmup/캐시augmentation차이는위와같이명시했다. 현재full학습완료/수렴효과/TTA개선은미확정이다.
