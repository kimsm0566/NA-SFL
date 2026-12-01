# 연산 성능 비율 보정 Implementation Plan

> 2026-11-30 문서 정리. 역사적 구현 계획: 이 파일은 작성 당시의 계획이며 현재 실행·위임 지시가 아니다. 현재 범위는 [연구 기억](../../11-30/01-project-memory/README.md)을 확인한다.


> **For agentic workers:** Use superpowers:executing-plans. 체크박스로 검증 기록을 남긴다.

**Goal:** 공통 연산 배율과 목표시간 오차 검사로 Server:Client20:1~2 시간 제어를 검증한다.

**Architecture:** 승인된 새 VGG5 bundle을 독립 결과 폴더에 복사한다. 공통 목표시간 함수에 `time_scale`을 추가하고 기존 pacing을 확장하여 엄격 모드에서 실행 하한 초과/대기 후 초과를 거절한다. 기존 native/FedOptima 호출 모두에 같은 설정을 전달한다.

**Tech Stack:** 기존 Python/PyTorch2.4/CUDA/Mininet, 기존 keepalive Docker.

**Spec:** [승인 설계](README.md). 2026-11-12 사용자: 네트워크 유지 선택 및 이 설계로 구현·검증 승인.

## Global Constraints

- 원본·활성 실행·기존 모델/registry는 보존한다. Git 저장소가 아니므로 승인한 독립 source 사본으로 격리한다.
- 모든 코드는 hsfl-keepalive 안에서 실행하고 실제 모델은 GPU0만 사용한다. GPU1의 별도 작업에 접근하지 않는다.
- GPU 회귀 suite는 실행하지 않는다. 이 변경에 필요한 짧은 실제 학습과 모델 없는 제어 검사만 수행한다.
- 모든 방법에 공통 배율을 사용하고 네트워크와 학습 수식은 유지한다. 장기 수렴 실행은 없다.

## Review Focus

- NaN/무한/0/음수/boolean 배율과 잘못된 오차 설정은 거절한다.
- W2 optimizer-only 차감에도 배율이 정확히 한 번 적용되어야 한다.
- strict가 없는 기존 설정과 0목표 auxiliary는 기존 동작을 보존한다.
- 대기 전 연산 초과와 대기 후 scheduler 초과를 모두 기록/검사하고 취소를 전파한다.
- 작은 Hybrid/Prototype 작업까지 검사하며, 두 방법의 배율/초기값/분할·네트워크가 일치해야 한다.

## Task 1: 목표시간·오차 제어

파일: 새 bundle의 `source/utils/na_sfl_compute.py`, `na_sfl_batch.py`, `deit_async.py`, `source/reference_external/FedOptima/hsfl/runtime.py`, `source/tests/test_compute_timing_control.py`.

인터페이스: compute `time_scale` 기본1, `timing_guard` 기본report, strict 허용 오차 `relative_tolerance=.05`, `absolute_tolerance_s=.002`. `pace_phase(..., compute=None)`는 기존 필드 외에 총 wall/초과 여부를 기록한다.

- [x] 새 제어 테스트 작성: 배율 적용·동일 연산량의 성능비·W2 Adam 차감·잘못된 설정·strict 실패·scheduler 지연·cancel·기존 기본값.
- [x] 기존 함수에서 의도한 실패를 확인한다.
- [x] 최소 구현하고 native/FedOptima의 pacing 호출에 compute 설정을 연결한다.
- [x] 새 검사와 기존 모델 없는 FLOPs/pacing 검사를 통과시킨다.

## Task 2: 분리 입력·GPU 실제 보정

파일: 새 bundle의 입력/설정·worker·manifest·로그. 기존 모델과 registry의 보호 hash를 실행 전후 확인한다.

인터페이스: Task1의 공통 compute 설정. 배율4096은100명 동시 실행의 실제87ms/목표73ms 초과로 거절했고, 코드·guard를 유지한 공통8192를 run05에서 검증한다. 최초 Hybrid 준비 비용을 별도 GPU 복제 모델로 분리하고 동일 고정worker/stream에서 Full/partial·1~10class를 준비한다. 실제 학습 상태와 RNG 불변을 GPU에서 검사하며 준비 wall은 별도 기록/원시elapsed 포함이다. 최초 실패와 warmup 계약 오류0round 실패를 보존한다. 실측으로 확인한 OS 깨우기 지연에 따라 연산 guard(max5%,2ms)/전체phase guard(max5%,20ms)를 분리했고, 역할별 실효 성능·성능비 각각1% 독립 검증을 추가했다.

- [x] 복사 전후 SHA를 저장하고 native/FedOptima 설정 일치·출력 소유·GPU guard를 검사한다.
- [x] GPU0 idle/CUDA를 확인한 뒤 새 모델의 실제100×500/B128·α=.5에서 각 방법1round를 실행한다. strict 오차 검사와 기존 drain/close·표본 수 검사를 유지한다.
- [x] 목표/실측과 전체 phase 오차를 원시 기록에서 독립 집계한다. full/partial·Hybrid 표본 작업을 모두 확인한다.

## Task 3: 산출·감사·보고

파일: 새 bundle 검증 JSON/CSV·기존 공통 그래프, 이 README/PLAN, docs 인덱스.

- [x] 정확도 비교(검증1R 명시)·각 방법 대표 timeline/최대 큐와 시간 범위를 제공한다.
- [x] 평균 대기 수/비어 있지 않은 비율과 공통 배율·새 조건의 한계를 보고한다.
- [x] 변경 diff·새 source SHA·원본/모델 보존을 검증한다. 별도 최종 리뷰 후 필요한 수정만 검사한다.
- [x] 검증한 범위와 미검증 FedOptima 실제 실행/장기 수렴/다른 GPU를 구분해 최종 보고한다.

현재 Git 저장소가 아니므로 skill의 Git commit/작업공간 스크립트 대신 날짜별 결과 폴더와 SHA/진행 기록으로 보존한다. 승인된 구현을 이 세션에서 직접 계속하며 추가 실행 방식 확인은 요청하지 않는다.
