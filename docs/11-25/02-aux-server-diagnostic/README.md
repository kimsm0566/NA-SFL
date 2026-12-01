# A2 Low-Entropy 정확도 · 동일 Test 샘플 Aux/Server 공동 정오답 · 클래스 빈도

**2026-11-26 완료 결과 검토:** `20261125_a2_aux_server_diagnostic/status.completed`·11/25 19:25:13KST 종료. fresh100R/300만 원본visits/100만 paired Test 예측이며 completion_review/paired_audit/paired_analysis PASS·원A2 replay exact다. 아래 시작 기록과 기존 joint 범위는 과거 이력이며 다음은 새 저장예측의 정확한 joint 개수다.

|R100 Test 집합|샘플|둘다정답|Aux만정답|Server만정답|둘다오답|
|---|---:|---:|---:|---:|---:|
|전체|10000|5340|3179|562|919|
|H<=.5|9793|5307|3130|518|838|
|H>.5|207|33|49|44|81|

Low-H Aux8437/9793=86.153%, Server5825/9793=59.481%. 실제 routed207개는 Aux82정답 vsServer77정답으로 서버순효과−5개다. EE85.14%/Local-only85.19%/FullServer59.02%/offload2.07%. Low-H에서도 서버가 고칠 수 있는518개가 있으나 전부 보내면 Aux만맞히는3130개를 잃어 순−2612개다. 따라서 threshold를 낮추는 것만으로 개선이 보장되지 않으며 더 좁은 entropy 구간의 효과는 별도 분석이 필요하다.

R100 **Test** high-H207개 중 해당Client의 최다 학습클래스는38개(18.36%). Client별high-H 개수를 고정하고 학습 prior로 예상한 비율45.40%보다 낮아, 최다 보유클래스 외 클래스에 상대적으로 집중한다. 207개/단일seed이며 모든 소수클래스가 어렵다는 일반화는 하지 않는다. 기존 학습방문890개 분석과 구분한다.

원시표/그림은 `src/results/20261125_a2_aux_server_diagnostic/main/seed42/A2/paired_analysis/`에 보존했다. 11/26 저장결과 대조(추가 학습·추론 없음)는 GPU1 recovery의 `result_review_20261126/review.json`에 있다.

**18:03:04KST 본학습 시작 확인:** 관리2547/child2609·GPU0 main_A2다. 제어9/CUDA평가1·3R×2batch smoke/30000Test paired predictions·원A2 정확도/가상시각/GlobalClient·10Aux hash exact replay PASS. source182/input동결·기존1379파일보호. smoke의final inference checkpoint와joint4셀표/그림도생성·감사PASS. 전체100R완료는아니며새status권위다.

사용자 2026-11-25 A/B 요청 및 **A2 fresh100R 승인**, 후속 Client별 고엔트로피 클래스가 로컬 다수/소수 클래스인지 분석 요청에 따른다. 기존 모델/checkpoint·Test sample logits가 없어 기존 A2의 joint4분할을 정확히 소급복원할 수 없다. 새 `src/results/20261125_a2_aux_server_diagnostic/status.json`이 실행 권위다. 완료를 뜻하지 않는다.

## 기존 기록으로 확인한 사실

기존 A2 R100 accepted9793(97.93%)/Aux정답8437·AcceptedLocalAccuracy86.1534%. 같은 Low-H 집합에서 Server 정답은 전체5902−routed77=5825·정확도59.4813%다. High-H207개에서는 Aux82정답39.6135%/Server77정답37.1981%. Low-H 전체를 Server로 보내면 순정답−2612개지만, 더좁은entropy구간에서도항상해롭다는뜻은아니다. 현재EE8514 vsAllAux8519로순−5개다.

기존 Client별 marginal로 계산한 정확한 joint 범위만 존재한다. Low-H: 둘다정답4469–5825/Aux만정답2612–3968/Server만정답0–1356/둘다오답0–1356. High-H: 둘다정답3–60/Aux만정답22–79/Server만정답17–74/둘다오답51–108. 범위는측정된joint개수가아니며각셀의가능범위는독립적으로선택할수없다. 기존 [범위/순효과/정확도](../../../src/results/20261124_early_exit_new_d_attempt02/main/comparison/aux_server_analysis/)에보존.

## 새 학습과 계측

- 기존 A2와 동일 seed42·fresh100R·GPU0 A5000, ResNet18/CIFAR10/cut2/10×3000/α.1/B128-last56, NewD/Top100/MAX/C.1하한/R1R2full·기존100R독립ULDLtrace/Client1.5·Server20TFLOPS/Adam/FedAvg/독립Aux를 유지한다. threshold.5·KD/proxy/replay OFF. threshold튜닝·추가seed·재개·자동재시도·추가학습없음.
- 기존동결source172를복사해 학습helper는그대로유지한다. 평가함수에는순수기록hook만추가하고종료시inference전용checkpoint저장만추가한다. 평가전후모델/RNG불변은계속검사한다.
- 매라운드 Test10000개 전체의 `auxiliary_logits`, `server_logits`, normalized`entropy`, `label`, 원Test`sample_id`, `client_id`, 두prediction/accepted flag를 `test_predictions/roundNNN.npz`로저장한다. eval모드에서GlobalBackbone+각LocalAux+현재Server·같은샘플을사용한다.
- 매라운드 joint4셀을 전체/Low-H/High-H로집계한다. 네셀합과두모델정답카운터를대조한다. Aux오답/Server정답은서버도움, Aux정답/Server오답은서버손해이며순효과는두개수차이다.
- 원TestIDs10000장중복없음/entropy정의/logits재계산정답/Client당모델hash/원A2 EE·FullServer·offload·가상시각·server sample exact replay를확인한다. 본학습전제어9/CUDA평가1→3R×2batchsmoke→원시/replay감사/공동표보고→fresh100R다.
- 마지막모델은 `final_inference_checkpoint.pt`에GlobalClient/Server/각Aux와학습/Test분할·설정/hash를저장한다. optimizer/학습재개는지원하지않는다. 매Rlogits로향후threshold진단이가능하나이번threshold변경/최적화는하지않는다.
- 주시간은가상학습+집계/모델전송·평가/보고/checkpoint제외. 원4표준그림은EEprimary로계속생성하고 paired_analysis에정확한joint표/그림과클래스비교를별도생성한다. 새결과는data디스크physical+logicalsymlink다.

## 고엔트로피 클래스 분석

정답label 기준 H>.5샘플의 클래스별개수·해당Client의학습클래스수/비율/순위·고엔트로피집합내비율·클래스내고엔트로피발생율·학습비율대비enrichment를기록한다. 많은원표본때문에개수가큰경우와진짜과대표집을구분한다. High-H0개Client는조건부비율null. sparse class의큰enrichment는표본수와같이본다.

기존 **학습방문기록**은 [100R×Client×class표/그림](../../../src/results/20261124_early_exit_new_d_attempt02/main/comparison/high_entropy_class_analysis/)으로분석완료. 각R모든30000원본방문이며Client별label수가실제train분할과정확히일치한다. R100 high-H890개중각Client의최다보유class는211개23.7079%. Client별high-H수고정·trainprior대로기대하면47.1150%. 따라서최다보유class가보유량대비적게나타나고다른class에상대집중하는경향이다. **Test 결론은아니다.** C1은해당Rhigh-H0개라비율미측정이다.

C3 사례: frog2081/3000=69.37%이나high-H41/148=27.70%; cat80/3000=2.67%이나30/148=20.27%; dog285/3000=9.50%이나37/148=25.00%. class내고엔트로피율은각1.97/37.50/12.98%다. 소수class가항상더어렵다는일반화/인과주장은하지않는다. 새실험은동일분석을 **Test 샘플**에도적용한다.

## 코드/권위

2026-11-25 보조넷추가연산비용요청: 기존동결ResidualAux를meta/FX로검사해forward151587338FLOPs/sample·params296714를시스템과exact대조했다. Conv/Linear MAC=2FLOPs, BN7ops/element·ReLU/합/pool포함. 현재시계의backward=2×forward·Adam14ops/param/step근사로추가비용은`3*B*151587338+14*296714`FLOPs/batch. B128 forward19.403179264GF/backward38.806358528GF/Adam.004153996GF/합58.213691788GF. B56합25.470826780GF. Client당3000장/24step/R는1.364385737904TF,Client1.5TFLOPS가상추가.909590491936초/R. 기존ClientBackbone학습+Adam5.202769523712TF대비+26.2242%·합계6.567155261616TF의20.7759%. 전송대기포함전체round시간비율이아니다. 100R/Client136.4386TF·10Client1364.3857TF추가. Aux는전송비율과관계없이원본전체batch학습하며현재virtual.spec에서업로드전에이미직렬비용으로반영한다. GPU실측/정확autograd역전파프로파일이아니며CE/Softmax/entropy계산·정렬/메모리/런타임오버헤드는현재profile에서제외. [계산원시/레이어별ops/가정](../../../src/results/20261124_early_exit_new_d_attempt02/main/comparison/auxiliary_compute_cost/cost.json) 보존·새GPU학습/평가없음.

개발코드src/aux_server_diagnostic/, 실행은새bundle/source동결사본. 기존분석중빈그룹NaN JSON은null로명시보정했고학습재시도와무관하다. 원실험및원시/동결소스를보존한다. 진행은새status,완료는completion_review/paired_audit/paired_analysis를확인한다.
