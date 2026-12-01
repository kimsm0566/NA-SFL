# ProtoSFL 논문 대조와 프레임워크 개선 방향

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


2026-11-04 사용자 첨부 IEEE WCL 논문5페이지를 전체 추출하고, p.4 Algorithm1/그림을 원본 페이지로 확인했다. [논문 근거·우리 구조와의 차이·제안 기록 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0877). 코드 수정이나 새 실험은 하지 않았다. 아래 개선안은 우리 프레임워크에 대한 제안이며 논문에서 검증된 효과가 아니다.

## 논문이 검증한 범위

- p.3 Eq12~16: mini-batch cut-layer 특징의 클래스 평균, count 가중 CE, global prototype과 제곱 L2 정렬, Prototype gradient 반환.
- p.4 Algorithm1: 각 Client의 client/server-side parameter를 round 초기화하고 별도로 학습한 뒤 두 쪽 모두 round 말 집계한다. 전 선택 Client가 Prototype을 업로드한다.
- p.4 SectionIV: Fashion-MNIST, CNN(상세 구조·BN 정책 미제시),100명 중10명 선택, B32, Adam0.001,100round, Dirichlet0.1/0.3.
- p.5: alpha0.1에서 UL89.81% 절감을 보고한다. p.2 Eq10 시간 모델은 Client/Server 연산과 UL이며 DL/서버 queue 항이 명시적으로 포함되지 않는다. 우리 실제 TCP TTA와 측정 범위가 다르다.

우리 Shared Server FCFS, Fast8 SD+Proto/Slow2 Proto, CIFAR10/ResNet18/B128, v4 Fast residual Pseudo-SD는 이 논문의 직접 재현이 아닌 확장이다. 논문은 BN 분리나 Pseudo-SD 복원 품질을 검증하지 않는다. 따라서 논문 결과로 우리의 BN 가설을 확정하거나 v4의 성능을 보장할 수 없다.

## 현재 큰 문제3개

1. **학습 입력 분포와 BN 통계 혼합.** 같은 Server에 실제 SD·클래스 평균·Pseudo-SD를 넣는다. 실제 BN counter43,200/47,952회는 확인됐지만 성능 손실 기여도는 미측정이다. 단일 Shared Server에서의 안정성은 논문 Algorithm1과 별도로 검증해야 한다.
2. **평균 압축과 학습 목적 변경의 정확도 보존이 미검증.** `[128,16,16]` feature map을 클래스당 하나로 평균내고 Fast도0.5 SD+0.5 Proto로 바꿨다. Prototype 분류 약99%는 개별 이미지 분류가 아니다. Alignment도 논문 제곱 L2 대신 MSE다. 차원32768에서 beta0.1 MSE는 raw-L2 coefficient약3.05e-6이며, 논문은 수치lambda를 명시하지 않아 강도를 그대로 대응시킬 수 없다. 단순히beta를32768배 올려야 한다는 뜻은 아니다.
3. **Prototype 모드와 Residual의 품질 제어가 부족.** Slow0/5는 고정 Proto 모드이며 v4는 이전 round Fast residual을 현재 Slow mean에 더한다. 클래스/개수/직전 round 검사는 있으나 분포 적합성·학습 품질에 따른 SD 복귀 정책은 없다. 짧은100round wall과70% TTA 개선은 다르며 v3/v4는70% 미도달이다.

## 개선 방향3개

1. **원본 SD 학습을 기준으로 안정화한다.** Shared Server를 유지하되 SD/Proto/Pseudo의 BN running statistics를 분리하고 평가에는 SD 통계를 쓴다. Fast 원본 CE를 기준으로 Prototype을 보조 목적에 두고 가중치를 재검토한다. BN 변경과 손실 변경은 개별 비교해 원인을 구분한다. `fast_proto_weight=0`만으로는 현재 Proto forward/BN 갱신이 제거되지 않으므로 실제 경로를 확인해야 한다.
2. **정보량에 따라 Prototype 수와 SD 보충을 조절한다.** 클래스 내부 변화가 큰 경우 여러 중심(예:2~4개는 시험 출발점)을 보내거나 일부 batch를 원본 SD로 갱신한다. 클래스별 충분한 샘플 수·전송 예산을 확인하며 대표성 보존과 통신량 증가를 함께 측정한다. 이는 논문 Eq12의 한 클래스 한 평균을 확장하는 제안이다.
3. **네트워크와 품질을 함께 쓰는 모드 선택을 만든다.** 빠른 링크에서는 SD, 느린 링크에서는 품질이 확보된 Prototype, 오래되거나 맞지 않는 Prototype/Residual에는 SD refresh를 선택한다. 사용 버전/age는 이미 일부 기록하므로 분산·confidence·최근 손실/원본-SD 대조에서 얻은 품질 지표를 추가하는 방향이다. Prototype 횟수·정확한 전송 bytes·관측 wall·공통 목표 정확도 TTA로 평가하며 Pseudo-SD는 donor 품질이 확보된 경우에 제한한다.

우선순위는1→2→3이다. 동일 GPU·동일±10% 네트워크·동일 seed/분할에서 기준선과 한 요인씩 비교해야 한다. 현재는 어느 개선안도 구현하거나 효과를 검증하지 않았다.

[기존 원인 조사](../02-prototype-diagnosis/README.md) · [여섯 방법 비교](../01-na-sfl-all-methods/README.md).
