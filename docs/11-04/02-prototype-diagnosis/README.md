# v3/v4 정확도 저하: 확인된 동작과 원인 후보

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


2026-11-04 사용자의 질문에 따라 완료된 로그·동결 소스·최종 checkpoint를 CPU로 검사했다. 새 GPU 실행, ResNet forward/평가, 소스 수정, 추가 학습은 하지 않았다. **성능 저하의 인과 원인은 아직 분리 실험으로 확정하지 않았다.** [검사 원시 결과 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0875) · [입력/산출물 hash — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0876).

## 프로토타입 사용 자체가 정확도 저하를 뜻하지 않는다

[FedProto 원문](https://arxiv.org/abs/2105.00243)은 실제 local data의 분류 손실을 유지하고 global prototype으로 local representation을 정규화한다. [Prototypical Networks 원문](https://proceedings.neurips.cc/paper/2017/hash/cb8da6767461f2812ae4290eac7cbc42-Abstract.html)은 학습된 metric space에서 prototype과의 거리로 query를 분류한다. 따라서 prototype이 유효한 학습 도구라는 근거는 있지만, 우리처럼 중간 feature map을 평균내어 동일한 후반 CNN에 입력하는 방식의 정확도를 보장하는 근거는 아니다.

## 확인한 구조

1. v3/v4의 Fast8명도 학습 목적이 달라졌다. `na_sfl_prototype.py`의 Fast loss는 명세5.4대로 `0.5*L_SD +0.5*(L_ProtoCE+0.1*L_Align)`다. 원본 SD 분류 손실만 쓰는 baseline과 다르며 느린2명의 전송 객체만 바꾼 비교가 아니다. 계수0.5가 실제 학습 효과의 정확한 절반을 뜻하는 것은 아니다.
2. 원본 SD→Prototype 순으로 같은 Server model을 호출하고 같은 BatchNorm running statistics를 갱신한다. Slow는 Prototype만, v4는 추가 Pseudo-SD도 넣는다. Test는 averaged Client+Server의 원본 이미지/SD를 `eval()`로 처리한다. [PyTorch BatchNorm 공식 설명](https://docs.pytorch.org/docs/2.15/generated/torch.nn.BatchNorm2d.html)처럼 eval은 학습 중 저장한 running statistics를 사용하므로 입력 분포 혼합이 평가와 맞지 않을 가능성이 있다.
3. Slow의 class mean은 cut2의 `[128,16,16]` 공간 feature map이다. B128/partial56 배치가 클래스별 평균3~7개로 줄고, 마지막10round 평균 클래스 수는5.146개다. 클래스 내 자세/배경/어려운 샘플의 차이를 평균만으로 보존하지 못한다. 이후 Server는 convolution·ReLU·BN을 포함하므로 평균의 출력이 개별 출력의 평균과 일반적으로 같지 않다.
4. retained graph와 class mean을 통해 gradient가 Client로 돌아가며 count 가중 ProtoCE를 사용한다. `grad_p/count`는 평균의 정확한 chain rule이다. 같은 클래스 샘플들은 SD 경계에서 동일한 prototype-path gradient를 받지만 Client parameter gradient까지 같다는 뜻은 아니다. 또한 count 가중 loss가 있어 단순히 "gradient가 class count만큼 과도하게 작아졌다"고 결론 내릴 수 없다.
5. v4의 Pseudo-SD는 이전 완료 round Fast residual을 현재 Slow mean에 더한다. 같은 클래스·recenter·donor 최소 개수는 구현돼 있지만, Fast/Slow 및 round 사이의 feature covariance·좌표계 일치까지 보장하지 않는다. 원본 Slow SD를 복원한 데이터가 아니다. β0.1/γ0.25·Fast0.5:0.5는 초기값이며 성능 최적화 결과가 아니다.

## 실제 로그/상태의 증거

| 항목 | v3 | v4 |
|---|---:|---:|
| Server optimizer steps | 24,000 | 24,000 |
| 원본 SD forward | 19,200 | 19,200 |
| Prototype forward | 24,000 | 24,000 |
| Pseudo forward | 0 | 4,752 |
| Server BN counter (10개 층 모두) | 43,200 | 47,952 |
| Slow Prototype 분류 정확도, 마지막10round | 99.617% | 99.027% |
| Fast 원본 SD online train 정확도, 마지막10round | 86.907% | 86.553% |
| Fast 원본 SD CE, 마지막10round | 0.3851 | 0.3995 |
| Fast Prototype CE, 마지막10round | 0.0162 | 0.0247 |
| Slow Prototype CE, 마지막10round | 0.0159 | 0.0298 |
| 실제 Test 정확도, 마지막10round 평균 | 57.54% | 54.29% |

실제 checkpoint에서 BN counter와 로그 forward 합이 일치했다. 보관 중인 individual SplitFedV2/v1은 BN counter24,000, SplitFedV2+Concat은23,161이다. 평가/상태 조회는 이 counter를 늘리지 않는다. BN 혼합 동작은 확인했지만 **통계 분리/재추정 후 정확도가 회복되는지는 측정하지 않았다.** counter 증가 자체가 성능 저하의 증명은 아니다.

Prototype의 correct는 `prototype prediction correct * class count`로 집계하며 개별 이미지를 예측한 정확도가 아니다. Online train은 local model/train mode·시시각각의 Server를 쓰고 Test는 global averaged model/eval mode·held-out image를 쓰므로 두 수치를 직접 일반화 격차의 크기로 해석하지 않는다. 다만 평균 특징을 쉽게 분류하는 목적이 실제 이미지 평가 성능과 같지 않다는 점을 보여준다.

## 우선순위와 원인을 가를 비교

현재 우선순위는 **공유 BN 통계/입력 분포 → Fast의 학습 목적 변경 → 공간 feature의 평균 압축 → v4 residual 분포/시차**다. 원인 후보의 순위이며 검증된 기여도 순위는 아니다. 이전 v1/v2는 고정 링크이고 v3/v4는±10% 링크이며 source/FCFS도 달라, 현재 표만으로 특정 원인의 영향량을 분리할 수 없다.

먼저 같은 v3 loss/data/network에서 원본 SD와 Prototype의 BN running statistics를 분리한 조건을 비교하면 BN 가설을 확인할 수 있다. 그다음 Fast의 원본 SD 학습을 유지하는 조건과 Prototype 보조 목적을 추가하는 조건을 비교한다. v3 원인을 확인한 뒤 v4의 pseudo loss/Client gradient/이전 round donor 영향을 하나씩 분리한다. 이번에는 이러한 비교를 실행하지 않았다.

주의: 현재 `fast_proto_weight=0`만 지정해도 Prototype forward는 여전히 실행되므로 BN running statistics가 갱신된다. "Prototype 경로 제거" 실험으로 해석하려면 해당 forward의 실행 및 BN 통계 갱신도 구분해야 한다. 이 사항 역시 아직 코드 변경하지 않았다.

[명세5.4·5.5](../../11-01/04-na-sfl-v3v4/spec.txt)와 Loss/gradient 경로를 대조한 범위에서는 명세와 다른 명백한 detach/count 오류를 발견하지 않았다. 기능 검증 통과와 수렴에 유리한 설계인지는 별개의 검증 대상이다.
