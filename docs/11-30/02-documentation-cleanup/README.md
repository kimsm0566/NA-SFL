# 프로젝트 기억·Markdown·하네스 정리

작성일: **2026-11-30, Asia/Seoul**. 사용자 요청: 프로젝트Markdown만읽어도연구목적·생각의변화·실험상태를파악하도록문서와하네스를정리한다. 학습·모델추론은추가하지않았다.

## 정리 전 문제

- 조사대상Markdown293개·3,216,179B. 결과snapshot/데이터/권한제어메타데이터는제외했다.
- 루트AGENTS596줄·244626B에현재규칙,수개월의시작/실패/완료,다른모델제한,이미끝난PID가섞였다.
- ROOT README는11/02학습구조,docs와src README는11/22전후기록에치우쳐최신v2·진단을찾기어려웠다.
- 숨김 `.superpowers`에9월MicroSFL/VGG전용task brief/progress10개가남아있었다.
- 로컬링크4110개중1765개가없었다. 현재진입점6개,날짜문서1759개다. 대부분삭제된과거원시와관련되지만모든부재의삭제원인을추정하지않는다.
- A0진단의status/CSV는완료인데Markdown은실행형으로남아있었다. C/D·A0·v2라는이름이시기별로다른데통합지도가없었다.

## 수행한 정리

| 대상 | 처리 |
|---|---|
| AGENTS.md | 현재규칙·읽는순서만남기고짧게재작성. 과거원문전체보존 |
| ROOT/docs/src README | 현재연구진입점/목차/실제소스지도로재작성. 옛3개원문보존 |
| 연구기억 | 목적·연대기·방법·실험·가설·운영·문서대조·전수목록을한주제로연결 |
| 숨김하네스10개 | `archive/legacy-superpowers/`로이동. 자동작업범위와분리 |
| 옛PLAN17개 | 당시계획이며현재실행지시가아니라고표시. 삭제안함 |
| 날짜문서175개 | 변경전원문보존후부재링크1759개를명시적안내로연결. 수치/원시를추측해서수정하지않음 |
| 문서안후처리코드3개 | 바이트동일하게src/analysis로이동,원보고경로갱신 |
| A0진단보고 | 완료표·원시경로·가설해석갱신,모델없는재감사결과연결 |

제목이없던9/15문서4개에는H1제목을복원했고,그중계획2개에도역사계획표시를추가했다. title_normalization.json에기록했다. 최근보고서3개의정리전내용까지초기SHA와대조해보존했으며, **최초293개Markdown전부의원래바이트를현재파일또는아카이브에서확인했다**(original_markdown_preservation.json).

**현재기억의입구:** [연구 기억과 현재 상태](../01-project-memory/README.md). [이미있던문서/업데이트/채팅내용대조](../01-project-memory/COVERAGE.md)에항목별근거를남겼다.

## 없던 자료를 처리한 방식

날짜문서에서열리지않는링크는“원본없음”으로표시하고[원래경로목록](MISSING_REFERENCES.md)의고유ID로연결했다. 이미지가없으면깨진이미지로보여주지않고원본부재링크로바꿨다. 현재없는파일을그럴듯한다른결과로바꾸거나다시학습해복원하지않았다.

변경전문서는[아카이브](archive/README.md)에있다. 아카이브는원래바이트를지키므로옛상대링크가그대로남고현재위치에서는열리지않을수있다. **활성/날짜문서의링크검사와원문아카이브의보존은별개**다. 외부웹링크의현재가용성은이번로컬감사에서검사하지않았다.

## 검증·증거

- before_markdown_inventory.csv / before_local_links.csv / before_summary.json: 수정전전수경로·SHA·크기·링크.
- after_markdown_inventory.csv / after_local_links.csv / after_summary.json: 정리후목록·파일대상링크검사. 현재진입점과연구기억은누락대상0을강제한다.
- archive_manifest.json: 진입문서4개의보존경로·원본SHA와옛하네스목록.
- historical_document_changes.json: 날짜문서175개의전후SHA·원문보존위치·링크수·PLAN표시.
- code_moves.json: 스크립트3개의원위치/새위치·동일SHA.
- [전체Markdown목록](../01-project-memory/DOCUMENT_CATALOG.md): 원본/명세/계획/외부자료/아카이브를분류한목록.

최종파일대상링크검사에서 **아카이브를제외한현재·날짜별·명세·외부문서의끊어진로컬링크는0개**다. 아카이브는원본바이트보존을위해옛링크를유지한다. 따라서전체broken수에아카이브가남는것은의도된보존결과다. 제목fragment도별도확인했다. AGENTS는596→45줄로축약했다. 실제완료판정은final_validation.json을따른다.

코드는 `src/analysis/documentation_audit_20261130.py`와`documentation_repair_20261130.py`다. Audit의after는목록/검증을갱신하는반복실행용이다. Repair는이미한번수행한이동·원문보존작업이므로새정리없이반복실행하지않는다.

## 바꾸지 않은 것

학습알고리즘·하이퍼파라미터·실험원시·기존checkpoint·데이터·frozen source/input·외부코드README는변경하지않았다. 새로운학습·추론·seed·resume·후속튜닝을추가하지않았다. 결과symlink아래다량의과거snapshotMD는무결성보존대상으로제외했다.

`.git/.agents/.codex/.aws`는접근제한된메타데이터여서내용을추정하거나정리하지않았다. 이작업환경에서git status는실제Git메타데이터에접근하지못해실패했고,저장소를재초기화하지않고전후파일목록/해시로검증했다.
