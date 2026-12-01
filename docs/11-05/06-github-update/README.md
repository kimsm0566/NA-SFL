# NA-SFL GitHub 최신 소스·연구 결과 배포

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


최초 시작일: 2026-11-05 (Asia/Seoul). 대상은 기존 공개 `kimsm0566/NA-SFL`의 main이다.

## 설계·실행 계획

> For agentic workers: use superpowers:executing-plans for native execution and an independent reviewer before publication.

**Goal:** 검증된 최신 NA-SFL 코드·환경·실행 방법·확정 연구 결과를 공개 저장소에 올린다.
**Architecture:** 실행 중인 원본/대기 C는 변경하지 않고 검토 완료 C 사본의121개 소스를 별도 export로 복제한다.
GitHub main의 현재 head를 부모로 한 단일 commit을 게시하고 remote 전체 파일을 다시 검증한다.
**Tech Stack:** 기존 Docker/Python/PyTorch/pytest, GitHub Git Data API. 새 컨테이너/패키지/GPU 실행 없음.
**Spec:** 사용자의 최신 GitHub 게시 요청과 이전 공개 범위·다른 서버 재현 요청.

완료된 기존 초기 배포를 갱신하는 방식이므로 새 저장소나 새 학습을 만들지 않는다.
기존 main history를 보존하고 force push하지 않는다. 데이터·모델·전체 원시로그·개인 지침·인증은 제외한다.
보고용 정확도 곡선/요약은 별도 reports에 넣고 원시 산출물 내용은 변경하지 않는다.
FedOptima 외부 소스는 MIT 고지와 원본 commit/변경 범위를 함께 보존하며 의존성은 관측 버전으로 고정한다.

- [x] 1. 기존 remote head와 공개 범위·쓰기를 확인하고 frozen C 소스/실행 상태를 보존한다.
- [x] 2. export에 최신 소스·FedOptima 고지·필요한 의존성·portable 문서와 결과 요약을 구성한다.
- [x] 3. 데이터 없는 CPU 검사와 기존 데이터 연결 후 전체 CPU 검사, 환경/import/CLI/문서 링크/개인정보 검사를 수행한다.
- [x] 4. 독립 검토를 반영하고 allowlist/파일 hash를 동결한다.
- [x] 5. main head가 유지되는지 확인한 뒤 일반 commit으로 게시하고 모든 remote blob SHA1/SHA256을 검증한다.
- [x] 6. 실제 커밋·검증·실행 중 실험 보존 상태를 기록하고 임시 export를 정리한다.

## 주의할 경계

진행 중인 C/SD-only의 소스와 config는 변경하지 않는다. 배포용 README/환경 파일은 export에서만 갱신한다.
C의 B 조건은 구현·실험하지 않으며 C는 CPU 검증/실제 Smoke/100round 완료를 구분해 표시한다.
완료된 서로 다른 GPU·고정/변동 네트워크의 wall 차이를 알고리즘만의 효과로 해석하지 않는다.
기존 v5와 C는 누적 Client update 빈도와 pipeline이 함께 달라지므로 효과를 인과 분리하지 않는다.
새 서버 Docker 전체 build/GPU 학습은 이번 게시 검증에 포함하지 않는다.

## 인증

연결 앱은 public 읽기는 가능하지만 개인 저장소 쓰기를403으로 거절했다.
이전에 사용자가 제공·허용한 인증을 echo 없는 입력으로 받아 프로세스 메모리에서만 사용한다.
파일/환경변수/Git 설정/출판물에는 credential을 저장하지 않는다. 인증 유효성과 기존 main head를 확인했다.

## 게시 완료 — 2026-11-05 17:41 KST

- [공개 저장소](https://github.com/kimsm0566/NA-SFL), main commit [9577f12](https://github.com/kimsm0566/NA-SFL/commit/9577f12eecb424eea305ebfa5928f01fe881f1bb).
- 기존 bcbe4db 부모를 유지한 단일 일반 commit이다. force push·기존 경로 삭제 없이168파일/3,048,504bytes를 게시했다. 변경126개, 기존66개 경로 모두 보존했다.
- 원격168개 blob의 Git SHA1과 실제 내용을 내려받은 SHA256을 모두 대조했다. 공개 연결 도구로 commit/README도 재확인했다.
- v5·SD-only·C·Loss/BN, MIT FedOptima 참조/adapter,53개 의존성 lock·새 서버 설치/명령/구조/검증, 확정 요약/CSV/PNG를 포함한다.
- SD-only는17:28 완료100round/마지막10평균67.143%를 포함했고, C는 actual2roundSmoke 통과·본100round 진행 중으로 표시했다. B는 없으며 C100round 완료를 뜻하지 않는다.
- 데이터/모델/전체 원시로그/snapshot/개인 지침/인증은 공개하지 않았다. 기존 컨테이너·global package는 바꾸지 않았다.

CPU no-data490개(22.92초)·기존 CIFAR 연결 후505개(27.13초), 환경71개·pip·CLI·내부 링크·공개 범위 검사를 통과했다.
첫 no-data 검사의 Protocol import가 다른 테스트의 sys.path 부작용에 의존한 문제를 RED로 확인하고
**배포 사본의 해당 테스트 한 파일만** 독립 bootstrap으로 보완했다. 활성 runtime/config121개는 변경하지 않았다.
본학습 중인 canonical과 C 분리 사본은 여전히 원래 reviewed hash를 유지한다.

[게시 상태 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0983) ·
[168파일/hash·검증 근거 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0984) ·
[독립 검토 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0985) ·
[공개 파일/링크/개인정보 검사 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0986).

임시 export는168파일 압축본을 재검증한 뒤 삭제했다.
[게시 소스 압축본 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0987)의
SHA256은 `49cf0dbbbdaefcab8c3b4590a3065f73509080a9938a2d2a58f5590acc2dfc06`다.
초기11-02 배포·archive·원시 실험은 보존했다. 인증을 사용한 메모리 프로세스도 종료했다.

실행 중 C는 source121개가 동결되어 있으므로 공개 bootstrap 테스트 패치를 canonical에 덮어쓰지 않는다.
그 차이는 공개 archive/proof에 기록했고 학습 중 GitHub 게시를 위해 활성 Python/YAML을 수정하지 않았다.
