# 11월 15일 이전 결과 정리

2026-11-21

사용자가 `/home/sunmin/HSFL/src/results/`의 2026-11-15 이전 결과 삭제를 요청했고, 현재 실행의 의존 파일은 “100라운드 실험 완료 후 삭제”를 선택했다.

날짜 접두어가20261115보다 이전이며 실행 의존성이 없는84개 결과 폴더와31개 과거 로그/무날짜 폴더를 삭제했다. 결과 디스크로 연결된 심볼릭 링크는 실제 대상까지 삭제했다. 날짜 접두어를 우선하며 무날짜 항목은 파일명 내 날짜 또는2026-11-15 KST 이전 수정시각으로 판정했다. 11월15일 이후 결과·입력 논문PDF·registry 메타데이터는 유지한다.

남은15개 폴더에는 현재100R 실행이 검사하는 관리자 코드·SHA 보호 기록·모델이 있어 임시 유지한다. 독립 관찰기PID354가 새R100 status를 확인하고 관리145 성공종료·completion_review passed·네조건 각100R 완료를 모두 확인한 뒤 삭제한다. checkpoint_registry의 삭제된 폴더를 가리키는 항목도 제거한다. 실험 실패/중단 시에는 의존 파일을 삭제하지 않고 종료하며 학습을 재시작하지 않는다.

삭제 후에도 현재source152/input/previous13161/legacy모델19 보호 검사를 통과했다. GPU0는 main_s42_D0 본학습에 진입했다. 루트 디스크 여유는0에서 약9.2GiB로 회복했다. 값은 다른 작업에 따라 변할 수 있다.

- [정리 묶음](../../../src/results/20261121_results_cleanup/)
- [삭제 대상](../../../src/results/20261121_results_cleanup/inventory.json)
- [추가 대상](../../../src/results/20261121_results_cleanup/additional_inventory.json)
- [삭제 기록](../../../src/results/20261121_results_cleanup/deletion_events.jsonl)
- [관찰기 상태](../../../src/results/20261121_results_cleanup/watcher_status.json)
- [삭제 후 보호 검사](../../../src/results/20261121_results_cleanup/preservation_after_deletion.json)
- [정리 코드](../../../src/maintenance/purge_pre_nov15_results.py)

과거 문서에는 삭제된 결과의 링크가 남아 있을 수 있으며 역사 기록을 재작성하지 않는다. 과거 실험의 보호 스크립트도 삭제 후 실행을 보장하지 않는다. 현재100R 실행이 필요한 동안에는 의존 파일을 유지하고, 동결 학습 소스·입력은 수정하지 않는다.
