# SD Ratio Optimization Implementation Plan

> 2026-11-30 문서 정리. 역사적 구현 계획: 이 파일은 작성 당시의 계획이며 현재 실행·위임 지시가 아니다. 현재 범위는 [연구 기억](../../11-30/01-project-memory/README.md)을 확인한다.


작성일: 2026-11-07. Spec: [설계와 수식 검토](README.md).

사용자 후속 수정: full-round q_min baseline을 각 동일 scenario에서 비교하고, 정수 목적 동률은 worst absolute Fast/Slow gap을 우선한다. finite Ω11개를 기본으로 하는 수정 사본 `20261107_sd_ratio_round_budget`에서 fresh 검증한다. 이전 Fast-reference source174/B3R는 중단·보존하며 새 결과와 혼합하지 않는다. 기존1~3단계/표적CUDA는 통과했고 수정제어4개를 추가해87개를 통과했다. 4~5단계는 수정사본에서 수행한다.

Goal: 원래 v6를 보존하며 측정 기반 SD 비율 선택·class-aware SD CE를 opt-in으로 구현하고 실제5R 검증한다.

Architecture: frozen167 복사본에 기존 runtime hook과 세 policy/calibration 모듈을 추가한다. 기존 FCFS DES와 Mininet TCP를 재사용한다.
Tech Stack: Python/PyTorch CUDA/NumPy/기존Mininet/pytest, 기존 keepalive 컨테이너만 사용.

Global constraints: canonical166/GPU0 frozen167 불변, 별도 results 폴더, 모든 실행 Docker, 모델 CUDA 전용, 기존 모델·원시결과 보존, GPU 회귀 suite와100R 자동실행 없음.

Review focus: ceil vs legacy round/partial batch; no feasible candidate with nonmonotone FCFS; missing classes and weight mass; network receive waiting vs actual frame lifetime; calibration model/RNG/BN/Adam isolation; B/C plan provenance; disabled mode identical; R1 all Slow full SD.

- [ ] Task1 수식/선택: `utils/na_sfl_ratio_policy.py`, 모델없는 tests. exact ceil/bounded quotas/coverage rotation/dedicated RNG/CE per-sample weights/config invalid controls; RED 실행 후 구현/GREEN.
- [ ] Task2 측정/최적화: `utils/na_sfl_ratio_model.py`. frame bytes/affine link fit/server lookup/Client phase 측정/기존DES/actual count exhaustive and bounded beam/infeasible audit; analytical event and contention/bytes tests RED→GREEN.
- [ ] Task3 Runtime: `utils/na_sfl_ratio_runtime.py`와 config/pipeline/prototype/trainer opt-in hook. per-round q/full graph/weighted CE/validation/once plan/export; disabled old path 보존과 model-free contract tests RED→GREEN.
- [ ] Task4 CUDA/실제 실행: 표적 CUDA loss/VJP/checkpoint isolation 검사, isolated source freeze/독립review, 기존 GPU0 작업 보존확인. GPU1 A→B→C 각fresh5R/전원full data/실제Mininet, 실패시 중단/자체검증모델폐기. B/C q 동일, R1/R2 경계/steps/bytes/source/BN/count audit.
- [ ] Task5 결과: Client q/예측과실제/queue-idle/전송/정확도·TTA(미도달표시)/R1 overhead CSV/PNG/JSON과문서. source maps/기존canonical·GPU0·모델대장 hash 보존을 확인하고 변경/명령/한계를 보고한다.

이 저장소는 git checkout이 아니므로 git worktree/commit 대신 기존 관리 규칙대로 frozen map에서 격리 복사하고 SHA256 변경 대장으로 검토한다. 진행 대장은 결과 묶음 progress.md에 둔다.
