# VGG5·100명 — 분포별 알고리즘 정확도 비교

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


**후속 시간축 수정:** 아래는 원시 elapsed를 보존한 그림이다. 사용자 요청에 따른 현재 보고는 [학습+FedAvg 시간 비교](../04-training-fedavg-time/README.md)를 우선한다. SplitFedV2/v6는 평가·보고 시간을 제외했고, FedOptima는 평가와 학습의 겹침을 완전히 분리할 기록이 없어 원시 시간을 점선 참고값으로 표시한다.

2026-11-12 사용자 지시대로 **SplitFedV2·NA-SFLv6·FedOptima를 각각 한 축에 겹쳐**, Dirichlet α=.1과 α=.5에 대해 라운드–정확도/시간–정확도 총 네 그림을 만들었다. PiPAR의 완료 학습은 ResNet18·10명×3,000장 설정만 있어, 이번 VGG5·100명×500장 그림에 섞지 않았다. 다른 NA-SFL 버전/ablation은 포함하지 않는다.

공통 표시 조건은 CIFAR10·VGG5/cut2·100명×500장·B128·seed42·GPU0다. 그래프는 원시 공식 평가 정확도이며 smoothing·학습 종료 후 외삽은 없다. 비교 선의 색은 모든 그림에서 SplitFedV2 파랑, NA-SFLv6 주황, FedOptima 초록으로 동일하다.

**시간 해석 추가 확인:** NA-SFLv6는 누적 전체 로그의 반복 집계·저장 경로가 있고, 원시 elapsed에는 이 보고 처리 비용도 포함된다. α=.5 첫64R의 학습 구간은 v6/SplitFedV2 각각26.17/26.01초로 유사하지만 실제 elapsed/round는47.26/39.25초다. 특히 α=.1 v6 마지막10R에서는 학습약26초에 실제평가간격약121초다. 전체 시간 차이를 학습/통신 알고리즘만의 차이로 해석하지 않는다. [구간 분해·코드 근거·미측정 범위](../03-timing-audit/README.md).

[분포별 네 비교 그래프 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1408)

| 분포 | 라운드/정확도 | 시간/정확도 |
| --- | --- | --- |
| Dirichlet α=.1 | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1409) · [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1410) | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1411) · [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1412) |
| Dirichlet α=.5 | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1413) · [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1414) | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1415) · [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1416) |

| 분포 | 방법 | 공식 평가 수 | 마지막 정확도 | 최고 정확도 | 마지막10 평균 |
| --- | --- | ---: | ---: | ---: | ---: |
| α=.1 | SplitFedV2 | 46 | 56.35% | 58.34% | 55.839% |
| α=.1 | NA-SFLv6 | 188 | 61.26% | 67.16% | 63.677% |
| α=.1 | FedOptima | 49 | 15.70% | 21.15% | 18.226% |
| α=.5 | SplitFedV2 | 64 | 72.17% | 73.43% | 72.166% |
| α=.5 | NA-SFLv6 | 82 | 67.96% | 71.86% | 70.244% |
| α=.5 | FedOptima* | 15 | 11.01% | 19.86% | 15.167% |

FedOptima 가로축의 한 관측은 완료 local visit50,000개 기준이며 동기 global round와 동일한 스케줄을 뜻하지 않는다. 시간축은 원시 native elapsed를 분 단위로 변환했다. 초기 배포부터 학습·통신·집계·평가를 포함한 마지막 공식 평가까지이며 이후 모델 저장/보고 정리는 제외한다. 방법별 실제 종료 지점까지만 그렸고, α=.1 v6는 학습 도중 Early Stopping 정책을 추가했던 이력이 있으므로 동일 종료정책 적용 시점/동일 시간예산 비교라고 해석하지 않는다.

*α=.5 FedOptima는 15회 평가 뒤 Early Stopping 조건을 충족했지만 모델 보존 메타데이터의 bytes 누락으로 종료 처리가 실패했다. 저장된 최종 모델/공식 평가 로그의 일치와 텐서 유한성을 확인한 학습 결과를 표시했다. 기존 failed 상태를 보존하고 그림에도 별표로 구분한다. 누락된 통신·연산 상세 집계를 복원한 것은 아니다. [복구 근거와 IID 재개](../01-distribution-resume/README.md).

[요약 CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1417) · [전체444평가 CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1418) · [입력/그림 SHA·포함/제외 근거 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1419). 원시 config/metrics12파일의 전후 SHA를 대조했고 6개 곡선의 표본 수·마지막값·last10평균·단조 시간축·모델/분포 설정을 확인했다.

재현은 기존 컨테이너 `/workspace/HSFL/src`에서 `CUDA_VISIBLE_DEVICES= python results/20261112_vgg5_100_distribution_comparison/plot_comparison.py`로 수행한다. GPU 학습이나 기존 원시 결과 변경은 하지 않는다. 앞으로 정확도 그래프는 이 합본 규칙을 따르며, 대표 타임라인·최대 큐 그림은 각 방법의 실제 계측으로 계속 제공한다.
