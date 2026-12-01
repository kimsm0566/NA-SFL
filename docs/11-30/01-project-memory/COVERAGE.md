# 기존 Markdown·업데이트·채팅 내용 대조

작성일: **2026-11-30, Asia/Seoul**. “채팅에서통합”은기존문서전부에전혀없었다는주장이아니라,이번대화에서분명해진의도/해석을현재문맥에연결했다는뜻이다.

| 주제 | 정리 전 상태 | 이번 반영 위치 |
|---|---|---|
| 목표는TTA,SD최소화/Gradient제거는수단 | 개별v2명세와채팅에분산 | README·RESEARCH_HISTORY·OPEN_QUESTIONS |
| 큰최대큐보다지속큐·평균대기작업수중요 | 11/12이후개별감사에분산 | HISTORY·METHODS의지표정의 |
| VGG5왜느려졌나,증강lock/RNG/사전증강질문 | 당시문서·채팅에분산,현재설계채택여부불명확 | HISTORY에질문/관측/미채택제안구분 |
| 20TFLOPS/.1ms/실제6.33ms/8192중단 | 측정·보정·가상시계문서화됨 | HISTORY에왜실험방식을바꿨는지연결 |
| 네트워크환경변경·PipeSFL가정 | 문서있지만과거AGENTS기본값과현재충돌 | METHODS환경표와버전구분 |
| Phase1→2→2.5→Adaptive→D0–D3→MAX/Cap | 문서존재,목차가시작기록을중복나열 | HISTORY·EXPERIMENTS·전체CATALOG |
| C/D/A0/v2동명이의 | 단계별문서에정의는있으나통합구분없음 | METHODS첫표와구조별수식 |
| EE평가·Client별Aux·Test분할 | 11/24정책명확,루트설명미갱신 | METHODS평가계약·ROOT/SRC진입문서 |
| 개인화Local88%와공유Server비교의차이 | 채팅에서강조,단일정의진입점부재 | README·METHODS·OPEN_QUESTIONS |
| LowH/joint/Class/가벼운Aux/threshold | 문서화완료 | EXPERIMENTS결과표로근거연결 |
| 새v2FullServerprimary·C/D역할재정의 | 11/28문서있고AGENTS에긴요약 | METHODS상세·EXPERIMENTS·짧은AGENTS |
| C/D그래프,표준4개에대한사용자교정 | 채팅·별도그림에존재,일부목차누락 | OPERATIONS표준4종·C/D분석링크 |
| C 정체·복구원인·100%후idle | 11/29감사에문서화됨 | EXPERIMENTS·OPEN_QUESTIONS에연결 |
| A0 가설A/B/C,진단순서,Hybrid제안 | 실행문서에일부만존재,채팅해석분산 | HISTORY·OPEN_QUESTIONS에가설/제안/승인구분 |
| A0진단완료결과 | **status/CSV는완료,MD는진행형** | 11/29원보고갱신·현재README·EXPERIMENTS·11/30CPU재감사 |
| 초기MicroSFL/hetero-cut/DeiT역사 | 9–10월문서와긴AGENTS에상세기록 | HISTORY요약·전체CATALOG·원AGENTSsnapshot |
| 루트README/소스README | 11/02구조와11/22시작목록혼재 | 현재역할로전면갱신·원문보존 |
| GPU suite/최대5checkpoint/모델제한 | 시점다른지시가충돌 | OPERATIONS에서현재작업범위/후속명세우선·자동삭제없음명시 |
| 숨김하네스brief10개 | 9월작업지시가실행폴더에남음 | archive/legacy-superpowers로이동 |
| 과거PLAN/외부README/원시snapshotMD | 계획·참고·동결자료역할 | 삭제안함,목록에서종류분류·현재지시와분리 |

## 이번에 알 수 없는 것과 보존한 한계

- 저장되지않은LocalBackbone/optimizer/RNG를채팅만으로복원할수없다. 진단은한계를명시했다.
- 삭제된원시의옛결과는남은문서기록이며이번에수치재현을한것이아니다.
- 가설의통계적확증,여러seed검증,BN원인분리는아직없다.
- 모든사용자의명시하지않은생각이나이대화에없는외부논의까지알고있다고주장하지않는다.
- 접근제한된설정폴더와결과symlink아래의대량동결snapshotMD는수정/전수내용감사하지않는다. 보존대상과제외범위는감사보고에남긴다.

## 다음 대화에서도 잃지 않을 최소 문맥

먼저README의목표와완료상태를읽고,METHODS로버전을확인한뒤,해당EXPERIMENTS원시경로와OPEN_QUESTIONS를읽는다. 새숫자나판단이생기면이연결을갱신한다. 실행시작문장을AGENTS맨위에끝없이쌓는방식으로돌아가지않는다.
