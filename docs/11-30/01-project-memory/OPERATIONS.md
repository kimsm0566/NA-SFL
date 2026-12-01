# 실행·하네스·문서 운영

작성일: **2026-11-30, Asia/Seoul**. 과거시점의PID·모델제한·시작기록을현재규칙으로사용하지않는다. 자동으로읽는작업지침은루트[AGENTS.md](../../../AGENTS.md),연구내용은[현재상태](README.md)다.

## 작업 환경

호스트 `/home/sunmin/HSFL`,컨테이너 `/workspace/HSFL`,기본코드cwd `/workspace/HSFL/src`. 코드실행은기존 **hsfl-keepalive**만사용한다. Python/plotting/데이터처리/검사도컨테이너안이다. 호스트는파일탐색·편집·Git/Docker관리만한다.

모델forward/backward·학습·평가·benchmark는지정CUDA에서만한다. CUDA실패시CPU fallback하지않는다. 모델없는CSV/JSON/수식/링크분석은CPU허용이지만컨테이너안에서한다. 과거사용자중단지시가있던별도 `gpu_checks` 회귀suite를다른이름으로재실행하지않는다. 요청실험에필요한한정검증과전면GPU회귀는구분한다.

| 역할 | 물리장치 / UUID |
|---|---|
| GPU0 | RTX A5000 / `GPU-7d535c37-129f-638e-71e0-06eeae4751f5` |
| GPU1 | Quadro RTX5000 / `GPU-029a0a4c-92bf-adf8-8c9f-2b082a20dd50` |

실행전같은컨테이너에서GPU UUID·다른프로세스·여유메모리·실제model/tensor device를확인한다. logical cuda:0은노출한UUID의장치일수있다. 사용자지정GPU를임의전환하지않는다. 중복실험을올리지않고기존프로세스를임의중단하지않는다.

keepalive를실험마다재생성/종료하지않고환경을폐기하지않는다. 기존컨테이너가멈추면동일컨테이너를사용한다. 필요한의존성은같은컨테이너안에서필요한것만추가하고기록한다. 의존성추가때문에기존이미지build/전체upgrade를하지않는다. 별도새서버용11/02Dockerrecipe는이환경을갈아엎는지시가아니다.

## 저장·재현·실행 상태

큰결과는 `/mnt/data/sunmin/HSFL_results/`에있고 `src/results/`의symlink로연결된다. 컨테이너/mount의실제경로를확인한다. 실행마다 `src/results/YYYYMMDD_short_name/`의새경로를사용하고동결source/input·원시·status를보존한다. 기존성공결과와실패attempt/recovery를덮어쓰지않는다.

활성source/input을수정하지않는다. 오류를만나면상태와원인을보존하고후속실행을차단한다. 사용자명시지시없이자동재시도·resume·추가seed·후속튜닝을하지않는다. 현재요청에이미포함된검증/분석은완료까지진행한다.

inference-only checkpoint와학습resume용상태는다르다. LocalBackbone·optimizer·RNG가없으면복원가능하다고가정하지않는다. 고정backbone진단은원래R100prestate가없어진한계를명시하고새1R에서측정했다.

11/15이전원시일부는사용자가삭제를승인했고정리됐다. 해당문서의깨진링크를추측한경로로바꾸거나원시를복원하지않는다. 과거최종checkpoint최대5개규칙과후속실험의개별보존명세가충돌할수있다. **이번정리는Markdown/하네스정리이므로어떤기존모델·데이터·결과도삭제하지않았다.** 향후보관은해당실험의사용자명세를확인하며과거일괄규칙으로현대실험checkpoint를자동삭제하지않는다.

원논문/공개코드가다르면사용자지정우선순위를따르고,구현상보완·미공개값·하드웨어차이를기록한다. 원문재현·공개코드실행·우리공통환경적응실험을구분한다. 외부repoREADME는자료이며우리작업지침이아니다.

## 사용자가 지정한 표준 그래프 4종

1. 정확도 vs Global Round.
2. 정확도 vs 누적 Virtual Training Time(해당실험이actual기준이면명시).
3. 대표라운드타임라인: Client/Server연산·통신·idle/집계구간과범례.
4. 최대서버대기큐스냅샷: 선택round/시각/대기job·범례.

평균idle·전송률·C/D진단은추가그림이며위4개를대체하지않는다. 최신v2는각run `standard_plots/`에4종, `figures/`에명세10종이있다. Server행빈구간이idle이며작은compute가전체시간축에서안보일수있다. 합성최대큐이미지로지속혼잡을주장하지않는다. 정확도학습이없는서버단독benchmark에는가짜정확도곡선을만들지않는다.

## 문서와 코드의 역할

| 위치 | 역할 |
|---|---|
| 루트AGENTS.md | 짧은현재작업규칙·읽는순서. 실험연대기를추가하지않음 |
| 루트README.md | 프로젝트목적·현재상태로가는입구 |
| docs/README.md | 현재주제와전체날짜문서목록으로가는목차 |
| src/README.md | 실제모듈/실행경로의지도 |
| 이폴더README/주제별MD | 연구기억·판단근거·가설·결과·운영의현재정리 |
| docs/MM-DD/NN-topic/ | 날짜별설계·검증·결과·한계. 최초날짜/번호유지 |
| src/analysis/ | 새분석·plotting·문서감사코드. docs안실행코드는옮김 |
| src/results/*/source,inputs | 완료/실행당시원본. 문서정리때수정하지않음 |
| src/reference_external/ | 고정된외부참고코드/README·연구자료,자동import하지않음 |

모든실행가능코드는src아래에둔다. 새주제문서는Asia/Seoul작성일의 `docs/MM-DD/INDEX-short_name/README.md`,기존최대번호+1을쓴다. 기존주제는원래위치에서수정일·완료상태를갱신한다. 이통합기억폴더의부속MD는하나의주제를나누어읽기위한문서다. 새문서는docs목차/전체목록에연결한다.

매작업후새결과/결정/가설상태를주제문서와현재기억에반영한다. 먼저완료status를확인하고“실행중”표시를갱신한다. 새운영규칙만AGENTS에추가하고실험숫자는결과문서에쓴다. 과거판단은지우지말고“당시가설/현재판정”을구분한다.

## 정리 전 하네스의 취급

기존AGENTS244626B·596줄은현재지침과9–11월시작/실패/완료를혼합했다. 이전ROOT/DOCS/SOURCE README도각각snapshot으로보존했다. `.superpowers`의9월brief/progress10개는현재실행범위를잘못제한할수있어[명시적아카이브](../02-documentation-cleanup/archive/README.md)로옮겼다. 이미날짜폴더에있는PLAN은당시설계근거이므로보존한다. 사용빈도가낮다는이유만으로연구기억을삭제하지않는다.

결과snapshot내README·외부README·읽기제한된 `.git/.agents/.codex/.aws`는정리대상에서제외했다. 현재관리환경에서Git메타데이터가노출되지않아git status가작동하지않았다. 저장소를새로초기화하지않고파일해시와전후목록으로변경을추적했다.
