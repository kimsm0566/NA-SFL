# MLP128 Training Threshold .05 — 100R 학습 및 .05/.5 공동 평가

**2026-11-27 완료 결과 검토:** GPU0 `20261126_mlp128_train005_gpu0/status.completed`·01:38:17KST 종료. fresh100R/300만visits/100만pairedTest·completion/threshold/architecture audit PASS·최종checkpoint 재평가정수exact 및두logits/entropy차이0다. 아래 실행/검증중 기록은 과거다. 13개 합본파일SHA 및 저장R100 공동정답 분해를 추가학습·추론없이 대조했고 `result_review_20261127/review.json`에 기록했다.

|train tau|eval tau|R100 EE|last10 EE|R100 FullServer|R100 LocalOnly|R100 offload|서버교정/손실/순정답|
|---|---|---:|---:|---:|---:|---:|---:|
|.5(기존GPU1)|.05|76.02%|74.720%|64.81%|85.26%|51.75%|623/1547/−924|
|.5(기존GPU1)|.5|85.14%|85.482%|64.81%|85.26%|2.40%|53/65/−12|
|.05(새GPU0)|.05|74.27%|74.269%|68.41%|84.78%|62.15%|667/1718/−1051|
|.05(새GPU0)|.5|85.00%|84.824%|68.41%|84.78%|3.34%|83/61/+22|

동일 eval=.05에서 교정623→667(+44), 손실1547→1718(+171)로 순기여가−924→−1051(−127)이다. routed집합과Aux/Backbone모델도 바뀌므로 같은 샘플의 전후변화가 아닌 각 실험의 집계다. eval=.5에서는 순기여+22개(+.22%p)로 작게 도움이 됐다. 새모델 자체에서 .05→.5 변경은74.27→85.00%로 개선되므로, 학습/추론 threshold를 맞추는 것만으로 협력이 좋아진다는 가설을 지지하지 않는다. 서버의 전체 성능은 endpoint+3.60%p,last10은64.625→66.787%(+2.162%p)다.

누적가상시간11079.52→55509.19s(5.010배),SD93.423→289.712GB(3.101배); gradient도같은bytes다. 실제본학습경과5646.75s(94.11분)는 별도다. last20 평균라운드완료70.44→519.61s·Client평균syncidle39.37→353.97s로 악화했다. 새last20 실제전송비율slow60.11/medium71.79/fast60.79%;slow C는.1이지만D가평균.597이라MAX에서전송량을높였다. R100 실제19033/30000=63.44%전송·전송집합중H>.05비율94.45%로, threshold가직접선택필터가아니라는점도확인했다.

동일eval=.5의80% firstTTA는5936.85s/R31→14039.73s/R26,Stable3는6086.59s/R33→17125.15s/R31이다. 라운드수는줄어도가상시간은증가했다. eval=.05는두방법모두80%미도달. 단일seed·GPU1 vsGPU0수치경로차이가있으므로threshold단독인과/통계우세주장은하지않는다. 기존모델·GPU1중단15R·새학습원시보존·추가GPU학습/평가/재개/후속학습없음.

표/그림: 새bundle `main/comparison/{summary.csv,tta.csv,dual_evaluation.csv,budgets.csv,training_selected_entropy.json,early_exit_accuracy_vs_round.png,early_exit_accuracy_vs_time.png,offloading_vs_round.png,server_contribution_vs_round.png}` 및각PDF·manifest.

**2026-11-27 00:02:17KST GPU0 본학습 시작 확인:** `20261126_mlp128_train005_gpu0/status.running/main_MLP128` 관리3590/child3667이다. 제어11/CUDA평가1·3Rsmoke60Jobs/7680visits/30000pairedTest·원본입력/증강/partition/초기全모델/trace/비용/dual정수분해·checkpoint재평가두logits/entropy오차0·합본13파일SHA PASS. source202/input동결/기존5871보호·startup_review PASS. fresh100R진행중/전체완료아님. GPU1 중단15R는재개하지않는다.

**물리GPU 차이의 관찰:** 동일 초기모델/입력/Full warmup인 smoke R1/R2도 GPU1 baseline 대비 학습후 logits가 bitwise 동일하지 않았다(최대 Aux1.8023/Server.42534/normalizedentropy.036674). 해당값은 threshold 정책효과로 해석하지 않는다. GPU0 내 checkpoint 재평가는 오차0이다. 기존GPU1 baseline과 새GPU0 결과는 하드웨어차이가 있는 비교이며 threshold만의 인과효과를 완전히 분리한 실험으로 주장하지 않는다. 이를해결하기위한별도GPU0baseline학습은이번범위에서자동추가하지않는다.

**2026-11-26 사용자 GPU0 변경 지시 우선:** GPU1 원실험은 23:58:42KST에 완료15R에서 명시 중단했고 `20261126_mlp128_train005/status.stopped_by_user` 및 `user_gpu_change/`에 직전상태·중단근거를 보존했다. 미완료16R 원시는 부분기록일 수 있어 15R까지를 완료로 센다. 새 `20261126_mlp128_train005_gpu0/status.json`이 현재 권위이며 GPU0 A5000/UUID7d535…51f5에서 동일 seed42 fresh100R를 처음부터 실행한다. checkpoint resume가 아니다. 아래 GPU1 시작 기록은 과거 이력이다.

GPU0 전용 guard/manager UUID만 교체하고 제어11→CUDA평가→3R smoke/감사→checkpoint 재평가→fresh100R gate를 다시 수행한다. 기존 MLP baseline은 GPU1에서 학습했으므로 물리GPU 차이를 명시하고 virtual만 비교한다. 첫2R cross-GPU logits/entropy 오차는 측정·기록하며 bitwise 동일을 요구하지 않는다. 초기모델·partition·증강입력·trace와 비용정책은 exact 감사한다. GPU1 중단폴더까지 보호목록에 추가하고 활성 frozen source/input 수정·중복/자동재시도·재개·추가seed/후속학습을 금지한다.

**2026-11-26 23:38:55KST 본학습 시작 확인:** `20261126_mlp128_train005/status.running/main_MLP128`, 관리3456/child3539·GPU1이다. 제어11/CUDA평가1·3R×2batch smoke(60Jobs/7680visits/30000pairedTest)·원래분할/초기全모델/증강입력/trace·첫두라운드logits exact·D raw/Top-k/비용/dual 정수분해감사·checkpoint load후두logits/entropy차이0·합본13산출SHA PASS다. 학습수치14case(차이0)는9개학습helper SHA로재사용했다. source201/input동결/기존5330파일보호·startup_review PASS. 단일fresh100R 실행중이며 전체완료는 아니다. 새status가 권위이며 활성source/input수정·중복·자동재시도/재개/추가seed/후속학습없음이다.

사용자 최종 추천 범위만 실행한다: **B4 하나, train threshold=.05, seed42 fresh100R**, eval=.05와.5 매 라운드. 기존 train=.5 MLP128 100R를 재사용한다. B1/B2/B3(.3/.2/.1 학습), 추가seed, 학습재개, 자동재시도·튜닝·후속학습은 실행하지 않는다.

## 고정 조건과 변경점

기존 `20261125_lightweight_aux_gpu1_attempt03/recovery_01` 동결source/input을 기반으로 새 `20261126_mlp128_train005` 사본을 만든다. GPU1 Quadro RTX5000/UUID029a…dd50에서 기존과 같은 물리GPU를 사용한다. ResNet18cut2/CIFAR10/10×3000/B128-last56/Dirichlet.1/seed42·MLP128 Flatten32768→128/ReLU→10·Adam/FedAvg/독립LocalAux·detached全batchAuxCE·KD/proxy/replayOFF 유지다. 독립 UL/DL9–11/45–55/90–110Mbps 3/4/3명 매R 공통100Rtrace·Client1.5/Server20TFLOPS와 Aux비용을 그대로 유지한다.

**학습 변경은 D raw=p(Hnorm>.05) 하나**다. 기존 D1 관측 코드가 .5를 직접 사용하므로 새 source에서만 cfg.entropy_threshold를 읽도록 바꾼다. Settings 변경만으로 실제학습이 바뀐다고 가정하지 않고 원시entropy카운터로 감사한다. D는 이전 applied D로 .7d+.3raw, Δ.1, [0,1]; C 기존 하한.1/감소제어, MAX(C,D), R1/R2 Full·EntropyTop100 ceil(rB)·tie/order 유지다. threshold는 예산용이며 실제전송은 Top-k다.

평가는 postFedAvg GlobalBackbone+각ClientLocalAux+현재Server·동일 고정Test10000장·micro집계다. normalized H<=tau Local/>tau Server. **이번 primary는 aligned eval=.05**, secondary는eval=.5이며 두 값 모두 동일 paired logits에서 계산한다. 기존 train=.5의 eval=.05/.5도 저장Test예측으로 매R 재집계해 2×2 곡선을 만든다. 서로다른 평가기준 TTA를 섞지 않는다. Test로 threshold를 자동선택하지 않는다.

## 기록과 시간

매R Test 두logits/entropy/sample/client/정답 및 .05/.5의 EE/LocalOnly/FullServer/Offload/AcceptedLocal/RoutedServer·서버가고친오답/새오답/순기여·추론SD bytes를 저장한다. 각Client D raw/previous/EMA/applied·C·MAX최종계획·실제샘플비율은 controller CSV에 남긴다. 전송/미전송/전체SD normalized entropy의 count/mean/median/p10/p90/100bins를 Client별 및 전체로 보고하며 원시값/선택mask도 저장한다.

주시간은 virtual training+aggregation/model transfer, 평가·보고·checkpoint 제외. 실제CUDA시간 별도다. EE–round/time 및offload/서버기여 곡선, 70/75/80/85 first/Stable3 TTA(구간첫시각), SD/gradient전송량·완료시간/idle을 비교한다. 마지막 inference checkpoint 저장 후 새 프로세스 load 재평가로 logits/entropy및정수지표를 재현검사한다. optimizer/resume 미지원이다.

## 검증·실행·보존

신규 D 임계값 경계/100R EMA·인과성·Top-k 및 dual evaluation/micro/빈경로·RNG 제어검사와 기존 제어검사를 실행한다. CUDA평가fixture→3R×2batch smoke→controller/topk/실제bytes/비용·공통초기모델/원본증강입력/trace·첫두라운드logits exact·dual정수분해 감사→checkpoint load 재평가→smoke보고 통과 후 fresh100R다. 변경없는 학습·Adam 수치검증은 이전 성공 결과와 원helper SHA로 재사용한다. 새 smoke 외에 검증학습을 중복하지 않는다.

새 bundle의 source/input SHA를 동결하며 이전 보호목록 및 기존 MLP128/Linear recovery 전체를 보호한다. 활성source/input 수정·중복실행 금지. strictGPU1 idle guard·durable rounds highwater30분watchdog·에러후속차단이다. 모든 실행은 hsfl-keepalive 안에서 수행한다. 권위는 새 bundle `status.json`, 완료는 completion_review+threshold/architecture audits+checkpoint replay+main/comparison manifest다. 이 문서는 설계 기록이며 완료를 뜻하지 않는다.

개발코드 `src/training_threshold/`; physical `/mnt/data/sunmin/HSFL_results/20261126_mlp128_train005`, logical `src/results/20261126_mlp128_train005`.
