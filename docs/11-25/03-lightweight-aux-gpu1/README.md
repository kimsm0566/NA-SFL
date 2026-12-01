# A2-MLP128 / A2-Linear · GPU1 구조 ablation

**2026-11-26 완료 결과 검토:** 권위는 `20261125_lightweight_aux_gpu1_attempt03/recovery_01/status.completed`이며 11/25 22:58:14KST 종료했다. MLP128/Linear 각100R·총200R/600만 원본visits/200만 paired Test 예측·completion_review/architecture_audit/checkpoint재평가 PASS다. 두 최종checkpoint의 전체Test 정수지표 exact·Aux/Server logits 및entropy 오차0이다. 아래 시작/실패 기록은 과거 이력이다. 기존 Residual은 재사용했으며 추가 학습·추론은 실행하지 않았다.

|방법|R100 EE|마지막10R EE 평균|최고 EE|R100 FullServer|마지막10R offload|가상시간(s)|SD 업로드(GB)|
|---|---:|---:|---:|---:|---:|---:|---:|
|Residual|85.14%|83.182%|85.14%|59.02%|2.812%|11187.07|100.222|
|MLP128|85.14%|85.482%|86.43%|64.81%|2.575%|11079.52|93.423|
|Linear|78.51%|80.415%|82.68%|67.80%|0.081%|11055.95|94.286|

80% first TTA는 Residual R47/7189.19s, MLP R31/5936.85s, Linear R45/6955.27s다. Stable3는 Residual R53/7637.99s, MLP R33/6086.59s, Linear R91/10380.67s이며 구간 첫 시각이다. MLP는 last10EE +2.300%p/Stable3 TTA −20.31%/SD −6.78%다. Aux 학습 산술량은94.36% 감소하나 전체100R 시간은0.96% 감소로, 큰 연산량 절감이 같은 비율의 전체 가속을 뜻하지 않는다. MLP 파라미터는4195722개로 기존296714개의14.14배이므로 메모리 절감 모델은 아니다.

R100 MLP는 Aux-only85.26% vsEE85.14%, 서버분기240개에서 서버만정답53/Aux만정답65(순−12)다. Linear는 서버분기4개뿐이며 EE=Aux-only78.51%다. last10 EE−Aux-only는 Residual+.092%p/MLP−.192%p/Linear+.017%p다. MLP의 정확도 개선이 서버 협업 개선을 의미하지 않는다. 단일seed42·GPU0/1 물리GPU가 달라 가상시간만 비교하며 통계적 우세는 미확정이다.

결과 루트 `src/results/20261125_lightweight_aux_gpu1_attempt03/recovery_01/`의 `main/comparison/summary.csv`, `tta.csv`, 15종 PNG/PDF 및 `result_review_20261126/review.json`을 따른다. 독립 저장결과 검토에서 합본37개·GPU0진단7개 파일SHA와 세 모델R100 저장예측 정수카운터를 대조했다.

**19:38:01KST 본학습 시작 확인:** `20261125_lightweight_aux_gpu1_attempt03/recovery_01/status.running/main_MLP128`, 관리3239/child3253·GPU1이다. 제어11/각CUDA detach·평가fixture·14case학습수치차이0·두3Rsmoke(6R/120Jobs/15360visits/60000pairedTest)·원시/비용/초기BackboneServer/partition·증강입력exact·checkpoint재평가(두logits/entropy오차0)·합본37산출SHA PASS. source194/input동결/기존2721파일보호·startup_review.json PASS. MLP128→Linear 각fresh100R/총200R순차이며전체완료는아니다.

사용자 2026-11-25 첨부 **Lightweight Auxiliary Classifier Ablation** 명세·GPU1 실행 지시. 새 `src/results/20261125_lightweight_aux_gpu1_attempt03/recovery_01/status.json`이 권위이며 이 문서는 설계/검증/시작 기록이다. 완료를 뜻하지 않는다.

첫 `20261125_lightweight_aux_gpu1`은제어11통과후GPU사전검사에서중단됐다. Python -c subprocess의cwd가canonical src라PYTHONPATH보다우선하여원래GPU0 guard를import한경로오류다. CUDA학습/Smoke/본학습0R·GPU0실행수정없음/오류원본보존. attempt02는guard와모든자식프로세스cwd를새동결source로고정했다. strictGPU1조건을완화하지않았고첫실패폴더전체SHA도보호한다. 별도사본에서모든gate부터진행하며기존학습을재개하지않는다.

attempt02는두모델CUDA detach/평가fixture·各14case학습수치(차이0)를모두통과했으나smoke진입의import단계에서새lightweight_aux/models.py가既存namespace models패키지를가려중단됐다. 실제smoke/본학습0R·원본보존. attempt03은모델정의파일만architectures.py로바꾸고import를수정한별도사본이며두과거시도전체를SHA보호한다. import_preflight에서models.auxiliary/guard/architecture가모두새source에서해결됨을확인했다. classifier구조/학습하이퍼파라미터변경없음·검증gate는재실행한다.

attempt03는두smoke/원시감사/checkpoint재평가모두성공했지만3R내모든TTA가NR인합본barplot에None을그려보고단계가실패했다. 본학습0R·기존smoke/실패보고보존. recovery_01은보고파일의None→NaN변환만수정하고성공한두smoke를symlink재사용·검증학습/재평가반복없음이다. 기존193파일중report.py만변경·추가recovery manager1파일이며학습/평가/시간/모델파일SHA전부동일함을reused_verification.json에보존했다. 보고성공후처음으로본학습에진입했다.

## 명세와 실행 범위

- **MLP128:** `[B,128,16,16]→Flatten32768→Linear128→ReLU(inplace=False)→Linear10`. 파라미터4195722.
- **Linear:** `[B,128,16,16]→Flatten32768→Linear10`. 파라미터327690.
- GAP/BN/LN/Dropout/Softmax 레이어없음. 이전대화의GAP+Linear1290p와다른 **사용자첨부의Flatten구조**다. 두방법 seed42각fresh100R,MLP128→Linear순차·기존Residual100R재사용. 추가seed/Residual재학습/튜닝/학습재개/자동재시도/완료후후속학습없음.
- ResNet18/CIFAR10/cut2/10×3000/capacity-balancedα.1/B128-last56/원래Adam·학습률·wd·수명/FedAvg/FCFS/원본학습증강입력RNG동일. Aux만Client별독립초기화·기존seed namespace유지·全batchdetachedCE/NoAuxFedAvg. KD/proxy/replay/LocalBackboneCE없음.
- 기존A2 C하한.1·시간기준/감소제한,NewD raw=p(Hnorm>.5)/EMA=.7*previous_applied_d+.3*raw/변화.1/[0,1],MAX·R1R2full·EntropyTop100ceil(rB)·stabletie를그대로유지한다. 수식불변이어도Aux점수와시간피드백이달라실제C/D·전송량은다를수있다.
- Client1.5/Server20TFLOPS·독립ULDL3/4/3명9–11/45–55/90–110Mbps/매R재추출·동일100Rtrace. 모델전송/집계/FCFS/실제SDbytes기준동일. Aux의params/forwardFLOPs만각구조로교체하고Back2/Adam14계산정책유지한다. 비용중복계산을rawjob별로검사한다.

## 비용과 메모리

MAC=2FLOPs·bias/ReLU포함현재프로파일정책의meta/FX 결과:

|모델|params|Forward FLOPs/sample|Aux학습 FLOPs/R/Client(Adam포함)|가상추가초/R/Client|
|---|---:|---:|---:|---:|
|Residual|296714|151587338|1364385737904|.90959049|
|MLP128|4195722|8391434|76932668592|.05128845|
|Linear|327690|655370|6008433840|.00400562|

명세표와의작은차이는명세가생략한bias/ReLU·Adam을기존정책대로포함했기때문이다. MLP는params가기존보다약14.1배라weight/Adam메모리가크다. parameters/FP32weight/gradient/Adam이론값은inputs/complexity_*.json, 실제Client별학습후weight/buffer/optimizerTensor bytes와총GPUpeak는각run auxiliary_memory.json이다. Aux-only peak activation은독립측정하지못하므로null로표시하며전체GPUpeak를Aux전용으로해석하지않는다. 실제배치별Auxforward/backwardCUDA시간은sampling_batches.csv에기록한다. virtual과wall을혼합하지않는다.

## 평가/Checkpoint

공통Test인덱스10000장·Client별실제train비율분할을동일사용한다. postFedAvg GlobalBackbone+해당LocalAux+현재Server·eval/inference모드·모델/RNG불변검사. Hnorm<=.5Local/>.5Server. PrimarymicroEE·FullServer/LocalOnly/Offload/AcceptedLocal/RoutedServer 및Client·class정확도기록. 전체Test샘플의두logits/정답/entropy/client/원인덱스/예측/accepted를각RNPZ로보존하고joint4셀을전체/Low/High로집계한다. Class별EE정답도직접저장한다.

최종inference checkpoint에architecture/globalclient/server/10Aux/분할/config/hash저장. 학습후새프로세스에서같은GPU1모델을구축해checkpointload후전체Test를재평가하고정수지표exact·logits/entropy오차<=2e-6을검사한다. Optimizer학습재개는지원하지않는다. Checkpoint/replay평가비용은primary가상학습+집계시간에서제외된다.

## GPU/보존/검증 순서

GPU1 QuadroRTX5000 UUID029a0a4c-92bf-adf8-8c9f-2b082a20dd50/16GiB만노출한다. GPU0 A5000의진단실험을중단/수정하지않았고준비도중원실험이completed로바뀐것을확인했다. Residual은GPU0라실제하드웨어시간비교는하지않고가상시간정책만맞춘다.

source는GPU0동결진단사본을복사하고분리했다. 원controller/selection/adaptiveclient/BackboneServer학습·평가helper8파일SHA동일. Auxiliary생성factory연결, 선택구조비용프로파일,GPUguardUUID,architecture메타데이터/메모리저장외학습흐름불변. 기존완료Residualsource/inputs/raw및GPU0진단source/inputs/완료pairedTest/보고SHA를보호한다.

제어/meta검사→각모델CUDA detach/독립모델메모리→실제Client별평가fixture→기존학습수치14case→각3R×2batch smoke→원시/비용/공통분할초기모델감사→joint보고→checkpoint재평가→smoke합본→두fresh100R 순서다. 새strictGPU1guard/noapps/util0/free80%·durable rounds highwater30min watchdog/실패후속차단이다. 모든검사/실행은hsfl-keepalive안에서수행한다. 원본/실행중source수정·중복없음.

## 산출/완료 판정

각run의네표준그림PNG/PDF/manifest,합본EEround/time/FullServer/LocalOnly/Offload/학습·Testentropy분포/HighH비율/SD량·비율/라운드완료시간/idle비율/모델복잡도/TTA70/75/80/85first·Stable3/ClientEE·offload를생성한다. Stable3는구간첫round시각·확인round별도/미도달NR. Client/class/실제메모리/Client별C/D예산CSV와paired_analysis도제공한다.

physical `/mnt/data/sunmin/HSFL_results/20261125_lightweight_aux_gpu1_attempt03/recovery_01`+logicalsrc/results 경로. `completion_review.json`과두architecture_audit·checkpoint_replay/review 및 main/comparison 표/manifest가모두통과해야완료다. 첨부명세는inputs/user_spec.md,개발src/lightweight_aux/,실행source동결사본이다.
