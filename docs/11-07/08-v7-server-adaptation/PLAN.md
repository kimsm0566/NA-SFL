# v7 Server Adaptation Implementation Plan

> 2026-11-30 문서 정리. 역사적 구현 계획: 이 파일은 작성 당시의 계획이며 현재 실행·위임 지시가 아니다. 현재 범위는 [연구 기억](../../11-30/01-project-memory/README.md)을 확인한다.


> Execute inline with the executing-plans workflow; review the experiment code before GPU execution.

**Goal:** 같은 Round20 모델에서 BN 통계와 Server 가중치의 적응 효과를 분리한다.

**Architecture:** 기존175개 frozen source와 이전 특징 분석의 동일 split을 읽기 전용 사용한다. 새 실행기는 세 모델을 GPU1에서 순차 분석하며, 각 frozen Client가 만든 Full SD를 캐시해 A→B→C를 수행한다. Canonical 및 원래 모델/결과를 변경하지 않는다.

**Spec:** 사용자 후속 A/B/C 실험 지시. 구현 선택은 아래에 명시하며 새 λ 또는 backbone 공동 학습은 없다.

## 고정 실험 조건

- 입력: 원래v6 및 R11부터Con 적용 λ.1/.5의 동일 Round20 최종 checkpoint. 이전 feature analysis inputs/split SHA 확인.
- GPU1 UUID만 사용, 기존 hsfl-keepalive/PyTorch2.4.0+cu121, FP32·TF32 off. GPU0 실행 소스166/기존 frozen175 보존.
- Fit 원래30k, validation 기존 미학습20k 중 균형3k, Test공식10k. Client eval 및 파라미터/BN 고정. 평가 transform만 사용.
- A: checkpoint 그대로 validation/Test 평가, 기존 정확도 정확 재현.
- B: 원래Server weight/BN affine 고정. SD BN만 reset→momentum=None→seed42 무작위 혼합 fit30k/동일250배치120회 누적. 다른 모듈은eval. Test/validation은통계갱신에사용하지않음. 재계산 후eval 및 원래momentum복원.
- C: B에서 시작, B의 BN running buffers 고정. Server 전체 가중치(BN affine포함)만 CE1.0·fresh Adam lr.001/wd.0005/기본betas·eps로5epoch, B128/마지막48. 매 epoch 같은 전용 seed42 permutation을 세 조건에 사용. Client/특징 고정, Proto/Con/MSE/Mininet/pacing 없음.
- C epoch0(B)와1~5의 validation 정확도→낮은CE→이른epoch 순으로 최적 상태를 메모리에서 선택하고 C Test는 선택 후1회 평가. 전체 validation 궤적/학습loss를 보존한다. BN 고정이므로 B→C는 추가 weight adaptation 효과이며 BN+weight 공동 적응 실험과 다르다.
- 새 checkpoint/model파일 저장0, 기존 모델 등록대장 변경0. 학습된 Server는 측정후 폐기.

## 파일과 실행 단계

- [x] `src/results/20261107_v7_server_adaptation/test_control.py`: validation 전용 선택·tie·중복epoch·protocol 범위검사. 모델 없는 컨테이너 RED 확인.
- [x] 같은 폴더 `adapt.py`: protocol/control 함수·frozen SD extraction·A/B/C·수치/불변 guard·단계별JSON·실패 중단. 컨테이너 GREEN/AST 검증.
- [x] 같은 폴더 `protocol.json`/`inputs.json`: 실행 전 조건과SHA동결. 독립 read-only 검토 후 GPU1CUDA 확인/실행. 16:32 KST 시작, 전체 완료는 status 우선.
- [x] 같은 폴더 `render.py`: 완료JSON만 CPU집계, A/B/C정확도·회복량·BN변화·val곡선 CSV/PNG/PDF. 원시/소스/모델SHA·변경허용범위·프로세스종료 최종검증.
- [x] `README.md`·docs index·AGENTS 갱신. 단일seed/Warmup20R/추가FullSD및학습예산/고정BN의한계를명시하고BN/Server원인인과확정은하지않는다.

## 핵심 검증

1. Validation/Test 데이터누수: fit/val disjoint, label/sampleID/데이터SHA고정, BN에서는fit만참조,epoch선택에는val만참조.
2. DualBN domain: checkpoint 모델buffer가SD sidecar와정확일치함을확인, Proto통계는사용/갱신하지않음.
3. B에서파라미터불변/BN별120counter, C에서BNbuffer완전불변/Server파라미터만변경/Client모든상태불변.
4. C epoch0 fallback·5epoch실제완료·full30k/epoch 방문/유한loss·최적state선택후val재현.
5. 기존checkpoint/175source/canonical166 SHA보존, 새모델파일0·GPU1만사용·실행오류시다음조건중단.
