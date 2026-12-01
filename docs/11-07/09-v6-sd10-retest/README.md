# 원래 v6·SD10% 두 조건 GPU0 재실험

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


작성일: 2026-11-07 (Asia/Seoul).

사용자 후속 지시로 SD100% 변형을 원래 v6와 구분하고, **느린 Client의 SD10%+Prototype**과 **느린 Client의 SD10%-only**를 같은 W2 파이프라인에서 각 fresh100round 실행한다. Fast8명은 두 조건 모두 원본 SD100%다. 기존 SD100% 실행은 별도 ablation 이력으로 보존한다.

## 현재 상태

17:35 KST에 supervisor **453536**으로 지연 대기열을 등록했다. 확인 시 GPU0의 기존 PiPAR는74/100round 완료·75R 진행 중이었고 새 대기열은 `waiting_for_pipar`였다. 기존 PiPAR와 supervisor의 정상 종료·GPU0 해제·네트워크 정리를 확인한 뒤, 선택-gradient CUDA 검사→두 조건의 실제2round Smoke→두 조건의 fresh100round를 순차 실행한다. **대기열 등록은 GPU 검사·Smoke·본학습 시작/완료가 아니다.**

[실시간 status — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1139) · [supervisor 로그 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1140) · [시작 전 검증 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1141). 완료 여부는 status를 우선한다.

| 항목 | 원래 v6: `v6_proto_sd10` | `v6_sd10_only_w2` |
|---|---|---|
| 실제 method | na_sfl_trainer_sender_pipeline | na_sfl_pipeline_sd_only·q=.1 |
| Fast8명 | 전체SD 전송·서버Proto도 학습 | 전체SD 전송 |
| Slow0·5 | 전체배치Proto + 무작위SD10%를 한 Hybrid Job으로 전송 | 같은 무작위SD10%만 전송 |
| SD 선택 수 | B128→13 / 마지막B56→6 | 동일 |
| Pipeline | Trainer/Sender 분리·W2·2batch gradient평균 후한Step | 동일 |
| Loss | .8SD CE + .2(ProtoCE+.1MSE) | CE1.0 |
| BN | 원래 DualBN·affine공유 | SD-only 통계 |
| Client/Server Step |120/240회/round|120/240회/round|
| GlobalProto |완료round당 count가중집계1회|없음|

SD-only는 이전 사용자 선택대로 SD Loss 계수1.0을 유지한다. 따라서 Prototype 항만 제거한 엄밀한 단일변수 비교라고 표현하지 않는다. 과거 v5.5는 W1 SD10%-only였으며, 이번 조건은 **W2**다. v7 Local Contrastive·Residual/Pseudo·Aux·Concat은 사용하지 않는다.

공통 조건은 GPU0 A5000 UUID`GPU-7d535c37-129f-638e-71e0-06eeae4751f5`/seed42/ResNet18 CIFAR cut2/10×3000/Dirichletα.1/B128/Adam.001·wd.0005다. 새 FLOPs/FLOPS Client1~2·Server20 TFLOPS와 Fast100/100·Slow20/50Mbps·RTT10ms·round별독립±10%를 그대로 사용한다. 기존 fixed F.3/B.6초로 돌아가는 실험이 아니다. GPU1은 사용하지 않는다. Client방문30k/FedAvg3000weights/평가fullSD를 유지한다.

## 변경과 검증

진행 중 canonical166개는 수정하지 않았다. 검토 사본167개를 [launch_source — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1142)에 고정했다. 기존6개 runtime파일은 SD-only q.1 허용/Slow subset 그래프·cut gradient/typed wire실제13·6개/라운드 표본 검증/SD+Proto 실제 Forward work 합산을 지원하도록 변경했다. 과거 q1 default는 유지한다. 기존 검사1개는 q.1이 아닌 미지원q.2 거부로 바꿨고 신규 모델 없는 제어 검사1파일을 추가했다. **원래 PrototypeServer의 Loss·gradient·집계 파일 bytes는 그대로다.**

학습 방문B128과 전송N13을 분리한다. SD-only wire의 batch size는13/6이고, Client sample coverage/FedAvg는full128/56다. 선택 SD는 원래 full Forward 그래프의slice이며 Server의meanCE gradient를 group1/2만 적용해 원래그래프로 역전파한다. B/m 보정은 없다. Hybrid는 fullB Prototype count와 SD/Proto 두gradient를 유지한다. ClientF/B FLOPs는fullB, Server Forward work는 Fast B+C·Slow m+C이며 Adam은Job당1회다.

- 신규 제어 RED7실패→GREEN. 관련 config/실제CPU TCP/전송/집계 **48개 통과**, 큐의 선행조건/중복실행방지 **5개 통과**. CPU 모델 테스트·GPU 회귀 suite는 실행하지 않았다.
- 독립 read-only 검토에서 차단 문제 없음. 긴GPUidle대기 후 실행 직전에 source/hash를 다시 확인하도록 권고를 반영했다. 중복 supervisor는 기존 status/lock을 덮어쓰지 못한다.
- 실제 CUDA 정합성은 선행 PiPAR 종료 후 한 개의 표적 검사로 selected VJP/groupmean/oneAdam을 직접 검증한다. 이어 실제2round×두 조건의 데이터·선택인덱스·전송byte·BN/계산·step·drain을 확인한다. 아직 실행되지 않은 GPU 검사를 통과했다고 표현하지 않는다.
- 각round 기대값은30,000 Client visits /24,610 원본SD /Slow610선택SD /Client120Step /Server240Step이다. 서버Proto연산은 실제class수만큼 추가 기록한다.
- 완료 후 같은GPU0 SplitFedV2·SD100% ablation과 정확도/last10/TTA/시간/학습idle/통신량 CSV·PNG/PDF를 자동 생성한다. 모델은 실험별최종1개/전역최신5개 정책이며 원시로그/config/source/manifest는 보존한다. Smoke자체모델만 검증폐기한다.

[실행소스 SHA — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1143) · [관리자/설정 SHA — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1144) · [원래166 SHA — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1145) · [검토 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1146) · [계획](PLAN.md).

## 실행 기록

```bash
docker exec -d -w /workspace/HSFL/src/results/20261107_v6_sd10_retest_gpu0 \
  -e CUDA_VISIBLE_DEVICES= -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=2 \
  hsfl-keepalive bash -c 'set -o noclobber; python -u supervise.py > supervisor.log 2>&1'
```

이 명령은 이미 실행한 최초 등록 기록이다. 같은 경로의 중복 실행은 거부한다. 관리자는 CUDA context 없이 기다리고, 각 자식에만 GPU0 UUID를 노출해 기존 `run_exp_main.py --config ...`를 호출한다. 기존 PiPAR는 중단하지 않으며 선행 실패/새 조건 실패시 후속학습을 중단한다. 새관리자에게 중단신호가 오면 자신이 시작한 자식만 정리한다.
