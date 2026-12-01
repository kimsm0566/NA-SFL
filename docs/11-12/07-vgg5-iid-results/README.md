# 기존 VGG5·100명 IID 완료 결과

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


작성일: 2026-11-12. 기존 GPU0 IID 세 방법 완료 기록을 집계했다. 새 FedOptima 동일 VGG5 및 patience30 조건은 이번 결과에 적용되지 않았다.

| 방법 | R/평가 | 마지막 | 최고 | 마지막10 평균 | 학습+FedAvg | 평균/R |
|---|---:|---:|---:|---:|---:|---:|
| SplitFedV2 | 43 | 74.76% | 76.62% | 75.266% | 21.34분 | 29.78초 |
| NA-SFLv6 | 53 | 73.06% | 74.74% | 72.553% | 26.76분 | 30.29초 |
| FedOptima | 11 | 16.63% | 19.32% | 14.340% | 분리 불가 | 분리 불가 |

SplitFedV2는 R43에서 최근10평균75% 초과로 종료했다. NA-SFLv6는 최고 R43 뒤10회 미개선으로 R53, FedOptima는 최고 관측1 뒤10회 미개선으로 관측11에서 종료했다. 이번 실험에는 기존 patience10·75% 목표·10시간 상한이 적용됐다.

같은 초기 Client/Server 가중치, IID 분할,100명×500장·B128(마지막116)·seed42·Adam.001·GPU0·FLOPs/FLOPS·±10% 네트워크다. 원래v6는 Slow20명의 Prototype+Random SD10%, Fast80명의Full SD와W2를 유지한다. FedOptima는50,000 완료local visits당 비동기 관측으로 동기 round와 구분한다. 최종평가597,000visits이며 평가 중 완료visits 합515,512다. 이 조건에서 IID라도 FedOptima 수렴이 나빴으므로 Non-IID만으로 저하 원인을 설명할 수 없다. 원인 기여나 새 모델의 개선 효과를 입증한 결과는 아니다.

시간은 native 각 round의 training_wall_s_debug_only + aggregation_wall_s를 합산해 평가·보고/저장 구간을 제외했다. 학습 중 통신/Queue/pacing 및 모델 upload·FedAvg·broadcast는 포함한다. FedOptima는 평가와 Client 학습이 겹치고 완전히 평가만 수행한 시간은 복원할 수 없어 보정값을null로 두었다. 원시 마지막평가elapsed266.930초(4분26.93초)는 점선 참고값이며 다른 두 방법의 학습+FedAvg 시간과 직접 비교하지 않는다.

## 네 종류의 그래프

정확도는 세 방법을 합본으로 표시한다. PiPAR는 같은VGG5·100명 완료 결과가 없어 제외했다. 원시 정확도107점과 기존 표준24PNG/PDF의SHA를 확인했다. 재학습/모델 연산은 없다.

[IID 정확도 비교 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1478)

1. [라운드/정확도 합본 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1479) · [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1480)
2. [시간/정확도 합본 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1481) · [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1482)
3. 대표 라운드/관측 타임라인: 아래 표.
4. 최대 대기Queue 스냅샷: 아래 표. FedOptima는 실제 counter scheduler의SD sample buffer이며 Job FIFO가 아니다.

| 방법 | 대표 도착·서비스·Queue | 최대 대기 Queue |
|---|---|---|
| SplitFedV2 | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1483) | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1484) |
| NA-SFLv6 | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1485) | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1486) |
| FedOptima | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1487) | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1488) |

[요약 CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1489) · [107개 원시값/시간 CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1490) · [검증 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1491).

재현: 기존컨테이너 /workspace/HSFL/src에서 `CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 python results/20261112_vgg5_100_iid_results/report.py`. 원래 소스·로그·모델·그림은 덮어쓰지 않는다.
