# v5 Prototype 제거 비교 실험

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


최초 작성일: 2026-11-05 (Asia/Seoul)

## 100round 완료 — 2026-11-05 17:28 KST

최종65.72%·최고72.43%·마지막10평균67.143%, 학습~평가 누적11455.433초다.
기존v5는최종65.80/마지막10평균68.633%/11622.244초로 SD-only가마지막10평균1.490%p낮고166.811초빨랐다.
최초70% TTA는9350.426초이며 지속70%달성을뜻하지않는다. 같은GPU/초기값/분할/seed42/±10%링크를확인했다.
SD계수0.8→1.0과Proto목적/BN경로제거가함께적용되어정보량만의인과기여도로해석하지않는다.
원시100round/24000Jobs/300만visits·선택SD61000개·실제TCPbytes/BN/종료/manifest/source/최신모델감사를통과했다.
학습프로세스는종료했고C자동큐가후속Smoke→본학습을진행한다.
[완료 상태 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0942) ·
[비교 JSON — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0943) ·
[정확도 그래프 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0944).

사용자 요청은 v5의 Prototype을 완전히 없애고 Fast 8명은 전체 SD,
Slow 0·5번은 무작위 SD 10%만 서버에 보내 학습하는 것이다.
후속 답변으로 SD Loss 계수 **1.0**을 선택했다.

## 설계

- 새 method `na_sfl_random_sd_only`; 기존 v5 method/config/원시 결과는 보존한다.
- 기존 단일 `run_exp_main.py`, live_async, 실제 Mininet TCP, 공유 FCFS Server를 재사용한다.
- Client는 기존처럼 전체 B128/마지막 B56을 한 번 Forward한다. Slow는 v5의 전용
  `(sample_seed, round, client, batch)` RNG와 같은 선택 인덱스로 13/6개 SD와 해당 label만 올린다.
  서버가 반환한 선택 SD gradient를 같은 Client 그래프에 한 번 backward/step한다.
- Fast는 전체 SD, Slow는 선택 SD의 mean CE를 사용하며 계수는 전원 1.0이다.
  Prototype 생성/전송/Forward/Loss/집계, alignment, Pseudo, Aux, Concat은 수행하지 않는다.
- Server는 기존 `SFLV2Server`를 그대로 사용한다. 남는 BN 입력 도메인은 원본 SD 하나다.
  v5 Dual BN의 SD 통계/affine 동작과 같지만 사용하지 않는 Proto 통계를 만들지 않는다.
- Client 연산 pacing은 전체 배치 기준 F0.3/B0.6초를 유지한다. FedAvg도 기존 방문 수
  3,000/Client 기준이며 서버 SD 개수와 Client 방문 수를 별도로 기록한다.
- 테스트는 샘플링 없이 원본 SD 전체로 평가한다.
- v5와 같은 GPU1 UUID/seed42/초기값/Dirichlet0.1·10×3000/Adam0.001/wd0.0005/
  round별 ±10% 링크를 검증한다. 2round 실제 기능 확인 후 fresh100round를 실행한다.

Loss 0만 적용하는 방식은 Proto Forward/BN 갱신이 남을 수 있으므로 쓰지 않는다.
별도 학습기를 만드는 대신 기존 Client/Server와 TCP frame을 재사용하는 확장으로 한정한다.

## 구현 계획

> For agentic workers: execute inline with `superpowers:executing-plans`.

**Goal:** Prototype 없이 선택 SD만 쓰는 조건을 구현·검증하고 v5와 비교한다.
**Architecture:** 선택 SD의 retained graph를 기존 Client에 연결하고 원래 SFL Server/TCP를 사용한다.
**Tech Stack:** 기존 PyTorch, pytest, Mininet, Matplotlib; 추가 의존성 없음.
**Spec:** 이 문서의 설계와 사용자의 SD Loss 1.0 선택.

### Task 1: Client·설정·실행 통합

- [x] `test_na_sfl_sd_only_cpu.py`: 새 method/config, B128→13/B56→6, Fast 전체,
  동일 RNG·선택 label·한 그래프/한 update·잘못된 gradient 보존을 먼저 실패시킨다.
- [x] `na_sfl_hybrid.py`의 새 `SDOnlyClient`와 config/CLI/Trainer 선택을 구현한다.
  기존 v5 Client와 Server는 변경하지 않는다.
- [x] worker에 선택 SD upload를 연결하고 방문/서버 표본 수를 분리한다.
  서버 batch 검사·CE 집계·추적/재개 metadata에도 유효 표본 수를 적용한다.
- [x] CPU 계약 검사와 기존 회귀 검사를 통과시킨다.

### Task 2: 비교 실행·보존·보고

- [x] 단일 CLI의 opt-in `--sd-only-experiment --baseline-reference <v5-run>`에
  baseline/config/hash/네트워크/초기값 검사, Smoke→fresh100round, 자동 비교를 연결한다.
- [x] Smoke에서 60,000 Client visits/49,220 Server SD/480 updates/Slow 선택1,220개,
  Proto0, 실제 TCP byte·종료·자체 checkpoint 폐기·기존 모델 보존을 확인한다.
- [x] 독립 코드 검토와 최종 CPU 검사를 통과한 소스를 동결하고 GPU1에서 실행한다.
- [ ] 본학습 종료 후 정확도/last10/TTA/통신/시간 비교 PNG/PDF/CSV와 원본 hash 감사를 저장한다.

Review focus: partial B56, 잘못된 sample ratio/IDs, 선택 label 불일치, 유효 서버 표본 수,
실패한 Smoke의 본학습 차단. 각각 영구 CPU 검사 또는 실제 Smoke 감사로 검증한다.

## 작업 기록

- Git 이력이 없는 작업 폴더이므로 현재 bind mount에서 변경한다.
  변경 전 소스108개와 checkpoint 대장은 결과 묶음 `before_source/` 등에 보존했다.
- 최초 전체 CPU 기준선은 378통과/1실패였다. 실패는 외부 FedOptima 전용 `tqdm` 경로가
  없는 실행 환경 때문이며 해당 전용 `.hsfl_deps`를 지정해 재검사한다. 전역 설치는 하지 않는다.
- 결과: `src/results/20261105_v5_no_prototype_seed42/`.
- 해석: v5 대비 Prototype 제거에 더해 SD Loss 계수0.8→1.0이 바뀐다.
  Client 전체 Forward/BN coupling은 유지되므로 비선택 이미지를 전혀 계산하지 않는 실험은 아니다.

## CPU 검증

구현 전 새 검사7개 실패(없는 method/Client와 잘못된 Server 표본 수)를 확인하고 구현 후15개를 통과했다.
관리자 설정 일치/Smoke 실패 차단2개도 구현 전 실패를 확인했다. 이후 선택 SD의 Client/Server
gradient를 로컬 mean CE=1.0 수식과 직접 대조하는 검사를 포함해 현재 전체 **397개 통과**다.
이는 작은 합성 CPU 계약 검사이며 CIFAR/ResNet의 CPU 학습 실험은 아니다.

```bash
docker exec -w /workspace/HSFL/src \
  -e CUDA_VISIBLE_DEVICES= -e PYTHONDONTWRITEBYTECODE=1 \
  -e PYTHONPATH=/workspace/HSFL/src:/workspace/HSFL/src/reference_external/FedOptima/.hsfl_deps \
  hsfl-keepalive python -m pytest -q -p no:cacheprovider tests
```

원래 v5 config를 읽어 새 config와 허용 차이(method/Proto 제거·SD1.0/출력/device)만 있는지 확인했다.
독립 읽기 전용 검토에서 신규18개를 별도로 통과했고 수정이 필요한 지적은 없었다.
검토는 실제 CUDA/Mininet, 장기 메모리 안정성, 수렴을 입증하지 않는다.
[검토 기록 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0945).
실제 GPU/Mininet Smoke 결과는 실행 뒤 이 문서에 추가한다.

## 실행 현황

2026-11-05 14:12:35 KST 관리 프로세스PID279352가 GPU1(UUID末尾`dd50`)에서 실행을 시작했다.
최초 단계는 실제2round Smoke(PID279381)이며 감사 통과 뒤 fresh100round를 자동 실행한다.
현재 이 기록은 Smoke 또는100round 완료를 뜻하지 않는다. 실행 시작 뒤 활성 Python/YAML111개를 동결했다.

[현재 status — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0946) ·
[관리 로그 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0947) ·
[Smoke 로그 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0948).

첫 Smoke round는 Test24.52%, Client30,000visits/240updates,
Server24,610SD/240updates로 실제 완료했다. Server BN10개 counter는 각각240이다.
이는 기능 확인이며100round 수렴이나 Prototype 효과의 결과를 뜻하지 않는다.

14:16:34 KST 실제2round Smoke와 감사가 완료됐다. Test24.52→31.86%,
Client60,000visits/480updates, Server49,220SD/480updates, Slow 선택1,220개,
Proto0, Server BN10개 counter각480과 실제 SD/gradient payload
6,451,757,600/6,451,363,840bytes를 확인했다.
동일입력/label/소유ID·선택인덱스·초기값/분할·실제커널링크·source/manifest hash·종료를 통과했다.
Smoke자체 모델은 finite/hash 검증 뒤 삭제했고 기존 체크포인트 대장은 불변이다.
peak allocated5,708,197,888→5,938,134,528bytes, reserved7,216,300,032→13,985,906,688bytes는
이2round의 관측값이다.

곧이어 새 초기값 **100round 본학습PID280306**을 GPU1에서 시작했다.
Run ID는 `na_na_sfl_random_sd_only_seed42_k0_b91727c8b5_20261105T051637Z_a06fb571`이다.
현재100round 전체는 진행 중이며, 완료 뒤 관리자가 정확도/last10/TTA/통신량/시간 비교와
PNG/PDF/CSV를 이 결과 묶음에 자동 저장한다. GPU0는 사용하지 않는다.
[Smoke 완료 감사 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0949) ·
[본학습 로그 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0950).

## 실행 명령

이 명령은 기존 컨테이너에서 지정 GPU1 UUID만 노출한다. Smoke가 실패하면 본학습을 시작하지 않는다.
두 단계는 각각 새 초기값이며 Smoke 모델을 재개하지 않는다.

```bash
docker exec -d -w /workspace/HSFL/src \
  -e CUDA_VISIBLE_DEVICES=GPU-029a0a4c-92bf-adf8-8c9f-2b082a20dd50 \
  -e NA_SFL_CONTAINER_NAME=hsfl-keepalive -e PYTHONDONTWRITEBYTECODE=1 \
  hsfl-keepalive bash -c 'exec python -u run_exp_main.py \
    --config configs/na_sfl_random_sd_only.yaml --device 0 \
    --sd-only-experiment \
    --baseline-reference results/20261104_proto_random_sd10_seed42/run_100round/na_na_sfl_proto_random_sd_seed42_k0_72a25ec6ea_20261104T071147Z_6d3d1e35 \
    > results/20261105_v5_no_prototype_seed42/supervisor.console.log 2>&1'
```
