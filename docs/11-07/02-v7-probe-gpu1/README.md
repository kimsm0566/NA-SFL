# NA-SFLv7 GPU1 5round Gradient Probe

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


작성일: 2026-11-07 (Asia/Seoul).

사용자 후속 요청으로 GPU1에서 **fresh5round Probe 한 번만** 실행한다. 기존 GPU0 네 방법 실험은 계속 유지한다. 이전 v7 준비 문서의 GPU1 미사용/실행 대기는 이 후속 지시로 변경되었다. Probe 후 후보 학습·100round를 자동 실행하지 않는다.

**완료 — 2026-11-07 00:45:50 KST:** GPU1 실제5round가 exit0으로 종료됐다. 학습~평가478.612초(7분58.6초), 최종 진단 Test35.24%/최고38.56%(r4)다. Local gradient 적용0이므로 이 정확도를 v7 Contrastive 학습의 성능으로 해석하지 않는다. 관리/학습 프로세스 종료와 GPU1 CUDA 프로세스 없음, GPU0 기존 실험 유지도 확인했다.

## Loss 및 gradient scale 결과

R1은 Local 계산이 없으므로 아래 표는 **R2~5, 업데이트 그룹 평균**이다. Fast384그룹/Slow96그룹, 총480개 동일 Client parameter-space gradient pair를 사용했다.

| Loss | Fast 원본 | Fast 가중 후 | Slow 원본 | Slow 가중 후 |
|---|---:|---:|---:|---:|
| SD CE ×.8 | .924268 | .739415 | 1.368974 | 1.095179 |
| ProtoCE ×.2 | .390188 | .078038 | .784134 | .156827 |
| MSE ×.02 | .238817 | .004776 | .247606 | .004952 |
| Local Contrastive | 2.155213 | 적용하지 않음 | 2.226396 | 적용하지 않음 |

| Client | Server gradient norm 평균 | Local gradient norm 평균 | cosine 평균 | cosine 음수 비율 |
|---|---:|---:|---:|---:|
| Fast | 2.005117 | .521760 | .227510 | 13.802% |
| Slow | 3.489922 | .273600 | .192847 | 13.542% |
| 전체 | 2.302078 | .472128 | .220577 | 13.750% |

명세의 `.2×median(G_server/(G_con+1e-12))`로 **λ_candidate=.883615505182052**를 얻었다. 후보는 **0 / .441807752591026 / .883615505182052 / 1.767231010364104**다. 실제 적용하거나 λ 학습을 시작하지 않았다. 이 후보의 Local/Server norm 비율 중앙값은 전체20.000%, Fast26.220%, Slow7.605%다. 전체 평균 비율은25.671%이며 median 목표와 구분한다. 공통λ에서도 그룹별 gradient scale 차이가 남는다. 후보λ를 곱한 Local Loss의 가상 평균은 Fast1.90438/Slow1.96728이며 실제 Probe 업데이트에는 포함되지 않았다.

이는 첫4개 측정 라운드의 초기 기준이다. 최적λ 또는 수렴 개선을 입증하지 않는다. 주로 양의 방향이지만13.75% pair가 음수이므로 후속 짧은 학습에서 정확도·충돌·시간을 함께 확인해야 한다.

[전체 JSON — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1065) · [Fast/Slow CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1066) · [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1067).

[R2~5 Loss scale — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1068)

## 완료 감사

- 150,000방문/Server1,200Steps/Client600Steps, R1 local skip120그룹/R2~5 local 측정480그룹/실제 local gradient 업데이트0.
- 매 라운드 global count30,000, R2~5 실제 Anchor DL4회×10명, payload211,520bytes/wire239,200bytes 확인.
- peak allocated10.781GiB/reserved15.473GiB는 이번5round 관측값이다. 장기 메모리 안정성을 의미하지 않는다.
- 완료 artifact55개/frozen source174개·실행 사본174개 hash 일치, canonical166개 불변, 기존 체크포인트 대장 bytes 동일, Probe 자체 모델 검증·폐기, network closed/cleanup error0을 확인했다. 전체 원시 기록은 보존했다.
- CUDA 회귀 suite는 실행하지 않았다. 이번 실제5round에서 그래프 재사용·동일 parameter-space gradient·Round1 skip·previous-round Anchor·두 gradient 동시 준비 후 한 Client Step의 기능을 확인했다. 후속 후보/100round/ablation은 미실행이다.
- 원래 준비 사본173개는 보존했다. 후속 실험은 실제 Probe와 source가 일치하는 **이 실행의 launch_source174개**를 사용해야 한다. 후보 설정 생성·짧은 학습·본학습은 별도 요청 단계다.

CPU 전용 사후 분석은 [analyze_probe.py — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1069)이며 모델 load/Forward/재평가 없이 원시 결과와 manifest를 검증했다.

현재 진행 상태는 [status.json — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1070)과 [원시 로그 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1071)를 우선한다. 완료 결과와 실제 검증은 종료 후 아래에 추가한다.

## 실행 조건

- GPU1 Quadro RTX5000 UUID `GPU-029a0a4c-92bf-adf8-8c9f-2b082a20dd50`만 CUDA에 노출. 기존 keepalive 컨테이너·독립 live_async threads/streams·실제 Mininet TCP.
- 원래 v6 Prototype+RandomSD10%, Fast8명 전체SD/Slow0·5 전체배치 Prototype+SD13(B56은6), W2/accum2, DualBN, Server0.8SD+0.2(ProtoCE+βMSE), β.1.
- ResNet18 CIFAR stem/cut2, CIFAR10/10×3000/Dirichletα.1/seed42/B128/last56/Adam.001/wd.0005.
- 기존 v6 Client F.3/B.6초. Fast100/100Mbps·Slow20/50Mbps·RTT10·round별±10%/rate_seed42. GPU0 새 FLOPs/SD100% 비교 설정과 구분한다.
- R1은 Anchor 구축 및 기존 Server gradient 학습만 한다. R2~5는 전체배치 Local Contrastive τ.1 및 parameter-space gradient를 측정한다. **Local gradient는 전 라운드 업데이트에 넣지 않는다.**
- Probe 자체 checkpoint는 finite/hash 검증 후 삭제한다. 기존 모델·공용 checkpoint 대장은 변경하지 않는다. Probe 모델을 다음 학습 초기값으로 사용하지 않는다.

## 소스 보존과 실행

검토된 준비 사본173개를 이 결과 묶음의 `launch_source/`로 복사했다. 실행기에서 Probe를 temporary checkpoint 대상으로 분류하는 작은 관리 변경1개와 해당 정책 검사4개를 추가했다. 모델/Server Loss/Local gradient 계산 코드는 준비 사본과 같다. 사전 모델 없는 검사35개 통과, CUDA 가능/정확한 UUID/device allocation 확인 후 실행했다. GPU 회귀 suite·별도2round Smoke는 실행하지 않았다. 요청된5round 자체에서 기능과 scale을 확인한다.

활성 canonical166개는 unchanged audit를 통과했다. 실행 중인 launch_source174개도 동결한다. [사전 소스 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1072), [실행 소스 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1073), [설정 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1074), [정확한 명령 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1075), [관리 코드 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1076).

```bash
docker exec -w /workspace/HSFL/src/results/20261107_na_sfl_v7_probe_gpu1/launch_source \
  -e CUDA_VISIBLE_DEVICES=GPU-029a0a4c-92bf-adf8-8c9f-2b082a20dd50 \
  -e OMP_NUM_THREADS=2 -e NA_SFL_CONTAINER_NAME=hsfl-keepalive hsfl-keepalive \
  python -u run_exp_main.py --config ../input.yaml
```

위 명령은 이미 supervisor347890/child347896으로 실행했다. 중복 실행하지 않는다. `launch_source/results`는 기존 프로젝트 공용 결과 폴더로 연결되고 원본 준비 사본은 보존한다.
