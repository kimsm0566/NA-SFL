# FedOptima model/data adapter

2026-11-05 (Asia/Seoul). Task1 구현·CPU 검증 완료. 학습/GPU 실행은 이 작업에 포함하지 않았다.

## API

`src/reference_external/FedOptima/hsfl/model_data.py`를 사용한다. HSFL `src`와 원본 FedOptima 디렉터리가 모두 Python import 경로에 있어야 한다. `hsfl/__init__.py`는 비어 있다.

- `make_models(seed=42, cut=2)` → `{'complete': nn.Module, 'client': nn.Module, 'server': nn.Module, 'auxiliary_net': nn.Module}`. 각 모듈의 `.model_type`은 해당 key다. CPU에서 생성하며 runtime이 GPU 이동/Client별 deepcopy를 맡는다. cut2만 허용한다.
- Client/Server/Complete는 현재 `models/model.py`를 그대로 사용한다. seed42 FullModel을 먼저 만들고 대응하는 원래 ordered state key를 Client/Server에 복사한다. 별도 key prefix가 없으며 Client key 다음 Server key가 Complete key 전체와 일치한다. 외부 CPU RNG를 보존하며 CUDA RNG에 접근하지 않는다.
- Aux는 원본 ResNet18 auxiliary의 Conv→BN→ReLU→MaxPool2→flatten→Dense 개념을 유지한다. cut2 입력128×16×16에 맞춰 Conv128→32/3×3/padding1/bias, BN32, MaxPool2, Linear2048→10이다. 초기화는 원본 ResNet처럼 Conv Kaiming/BN1·0이며 Conv bias/Dense는 원래 constructor 기본값이다. NA의 다른 Aux 초기값과 같다고 주장하지 않는다. `networks/layers.py`와 같은 연산을 직접 구성하여 사용하지 않는 NLP 의존성 import를 피한다.
- `make_loaders(seed=42, data_path='/workspace/HSFL/src/datasets', batch_size=128)` → `(training_loaders, test_loader, metadata)`. 전부 local CIFAR `download=False`다. metadata는 JSON 직렬화 가능하며 `partition_ids`, `partition_sha256`, `data_sha256`, `partition_metadata`, 크기/seed/augmentation 정책을 포함한다.
- 각 training loader는 `(images, labels)`만 반환한다. `.dataset.sample_ids`가 소유한 전체 원래 sample ID이며 `.last_sample_ids`, `.last_batch_size`, `.epoch`(1부터), `.batch_index`(0부터)는 마지막으로 반환한 batch를 설명한다. runtime은 `len(labels)` 또는 `.last_batch_size`로 visits를 세어야 한다. 1epoch24batch=128×23+56=3000장이다. `.num_workers=0`, `.drop_last=False`, `.batch_size`, `len(loader)`도 제공한다.
- 한 Client thread가 한 loader를 소유한다. Client별 epoch에 NA의 `round=epoch`, `local_epoch=0` shuffle/augmentation seed를 적용한다. 서로 독립적으로 진행하는 Client epoch와30000visits 전역 평가 round는 다른 개념이다. 첫 epoch 첫 batch를 기존 NA seed method/loader로 직접 대조했다.
- Augmentation은 현재 NA와 같은 RandomCrop32/padding4, RandomHorizontalFlip, ToTensor, CIFAR mean/std다. Client별 shuffle generator와 batch별 CPU RNG fork를 사용한다. 공용 `CPU_RNG_LOCK`으로 augmentation과 이 어댑터 model construction을 보호하며 CUDA RNG는 건드리지 않는다. 다른 코드가 학습 중 CPU global RNG를 사용하려면 같은 lock 규칙을 지켜야 한다. GPU의 모델 연산은 이 CPU augmentation lock 밖에서 실행한다.

## 검증

최초 구현 전 동일 테스트 명령은 어댑터가 없어8failed/6errors로 RED였다. 구현 후15개 focused CPU 검사가 모두 통과했다(5.92초). 모델 constructor/state/metadata·이미지 transform만 사용하며 모델 forward/backward는 호출하지 않았다.

```bash
docker exec -e CUDA_VISIBLE_DEVICES= -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=2 hsfl-keepalive bash -lc 'cd /workspace/HSFL/src && python -m pytest -q tests/test_fedoptima_model_data_cpu.py'
```

검사 범위: NA의 정확한 초기 Client/Server tensor 및 key순서, CIFAR stem/cut2, Aux 구조, seed 재현·CPU RNG 보존, 잘못된cut/batch_size 거부, 실제 local CIFAR의10×3000 disjoint 기존 분할, partial56/visit IDs, 두 Client thread의 schedule과 무관한 augmentation 재현, Test의 반복·RNG 보존, JSON metadata, 기존 완료v5의 초기값/partition/data hash 대조다. v5 raw summary는 변경하지 않았다.

같은 환경에서 `python -m pytest -q tests`도 시도했으나 다른 병렬 작업이 작성 중인 `tests/test_fedoptima_protocol_cpu.py`의 `hsfl.protocol` 미존재 import로 collection이 중단됐다. 이 시점의 전체 suite 통과를 주장하지 않는다. 통합 작업자가 완성된 모듈로 전체 CPU suite를 다시 검증해야 한다. GPU 검사 suite·GPU 연산·데이터 다운로드·패키지 설치는 실행하지 않았다.
