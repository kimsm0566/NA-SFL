# VGG5 라운드별 GPU 메모리 증가 원인

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


**핵심 원인은 라운드마다 달라지는 모델 연산 스레드·CUDA stream 조합에 따른 cuBLAS workspace 누적이다.** 실패한100명 실행의 동결 소스로10명 CUDA 재현을 수행했고, 같은 모델·Loss·W2·TCP 전송을 유지하며 연산 스레드와 stream을 고정한 진단 사본에서는6회 내내 종료 후 allocated가 일정했다. 원본 학습 코드나 실패한 실행을 수정·재시작하지 않았다.

## 측정 결과

각 값은 GPU 연산 동기화 및 해당 회차 FedAvg/optimizer reset을 마친 뒤의 **현재 allocated**다. 학습 중 peak나 nvidia-smi 프로세스 메모리가 아니다.

| 진단 조건 | 1회 완료 | 6회 완료 | 6회 뒤 cuBLAS workspace 수 |
| --- | ---: | ---: | ---: |
| 원래 매회 새 모델 worker/stream 객체 | 183.378MiB | 776.503MiB | 95 |
| 원래 방식 + 매회 Python GC | 183.378MiB | 760.253MiB | 93 |
| 고정 모델 worker + 고정 stream | 183.378MiB | 183.378MiB | 22 |

세 진단의 마지막 allocated는 모두 정확히 `workspace 수 × 8,519,680 bytes + 4,852,736 bytes`다. Python에서 관측한 CUDA tensor storage는 각각4,780,036bytes였다. allocated에는 allocator 반올림이 포함되므로 storage와 소폭 다르다. GC 진단의 마지막 native stack에서93개8.125MiB 블록 모두 `getNewWorkspace` 할당임을 확인했다.

GC 및 `torch.cuda.empty_cache()` 뒤에도 allocated는 변하지 않았다. GC 진단에서 empty_cache는 reserved를7,210,008,576→1,392,508,928bytes로 줄였지만 allocated797,182,976bytes는 그대로였다. 모든 연산을 동기화한 뒤 **진단 목적으로만** native cuBLAS workspace를 해제하자797,182,976→4,852,736bytes로 내려갔다. 즉 당시 실제 할당량755.625MiB가 이 작업공간이었다. 이 내부 해제 API를 매회 사용하는 것을 운영 수정안으로 제안하지 않는다.

[allocated/reserved 비교 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1322)

[PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1323) · [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1324) · [원시 비교 CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1325) · [집계 JSON — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1326)

## 누적되는 경로

동결 [deit_async.py:167 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1327)는 `run_async_round()`마다 Client와 Server의 CUDA stream 객체를 만든다. 같은 파일754~757행에서 모델 worker thread도 새로 시작한다. PyTorch는 물리 CUDA stream을 pool에서 재사용할 수 있으므로 매회101개의 새로운 물리 stream이 무한 생성된다고 설명하지 않는다.

PyTorch2.4는 cuBLAS handle을 스레드별로 확보하고, `(handle, stream)`을 키로 작업공간을 보관한다. 종료된 스레드의 handle은 pool로 돌아가지만 기존 조합의 workspace는 남을 수 있다. 새 worker들이 pool의 handle/stream을 다른 조합으로 배정받으면서 조합 수가 늘어난다. 이 GPU에서는 기본 workspace 크기가8,519,680bytes로, 실제 반복 블록 크기와 일치한다. [PyTorch v2.4.0 CublasHandlePool.cpp](https://raw.githubusercontent.com/pytorch/pytorch/v2.4.0/aten/src/ATen/cuda/CublasHandlePool.cpp)의 thread-local pool, workspace map, 기본 크기 계산을 대조했다.

실제 CUDA allocation stack은 다음 경로를 포함한다.

```text
CUDACachingAllocator::allocate
  at::cuda::getNewWorkspace
  at::cuda::getCurrentCUDABlasHandle
  at::cuda::blas::gemm
  at::native::slow_conv2d_forward
```

[GC 진단의 native stack 원본 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1328)을 저장했다. 이 메모리는 큐의 보관 용량이나 사용하지 않는 단순 allocator 캐시가 아니라 라이브러리가 참조를 유지하는 연산용 할당이다. 따라서 Python 객체 GC나 비어 있는 allocator 캐시 정리로는 해제되지 않는다.

## 함께 발견한 cuDNN 설정 문제

[sflv2.py:36](../../../src/utils/sflv2.py#L36)의 `sflv2_fp32()`는 다음 설정을 사용한다.

```python
with torch.backends.cudnn.flags(
    benchmark=False, deterministic=True, allow_tf32=False
):
    yield
```

설치된 `torch 2.4.0+cu121`에서 `cudnn.flags`의 **enabled 기본값은False**다. enabled 인자를 생략했기 때문에 이 범위에서는 cuDNN이 꺼진다. 모델 없이 실제 context 값도False임을 확인했고, 진단 allocation stack에 합성곱의 `slow_conv2d`→cuBLAS 경로가 나타났다. FP32/결정적 연산 설정이라는 함수 의도와 별개로 backend를 비활성화하는 문제가 있다.

다만 cuDNN을 끈 원래 설정 그대로도 worker/stream을 고정한 진단은 안정적이었다. 따라서 cuDNN 비활성화만을 누적의 단독 원인으로 보지 않는다. 활성화했을 때의 속도·수치·workspace 차이는 아직 측정하지 않았다.

## 진단 조건과 해석 범위

- 기존 `hsfl-keepalive` 컨테이너/GPU0에서만 모델 Forward/Backward/Adam을 실행했다. GPU1은 사용하지 않았다.
- 실패한649파일 동결 source의 VGG5/cut2/W2/Prototype+SD10% actor와 `TCPRoundTransport`를 사용했다. 원래100명 partition의 첫10명×500장/B128·last116을6회 처리했다.
- TCP는 실제 AF_INET loopback이며 Mininet shaping은 제외했다. 모델 FedAvg/optimizer reset은 native 메서드 그대로 사용하되 모델 전송은 제외했다. Test 평가·공식 정확도/TTA·본학습 재시작·checkpoint 저장은 없다.
- 세 조건은 각각 별도 프로세스다. persistent 사본은 원래 actor의 stream2곳/thread2곳 생성식만 치환하고 모델 연산 worker별 단일-thread executor와 고정 stream을 붙였다. TCP transport worker는 그대로 매회 생성한다. 집계 script가 정확히 그4치환만 있었음을 검사한다.
- `probe.py`는 완료된 진단 사이에 계측이 확장됐다. 최초 baseline은 Python stack/no final native clear, 이후 GC/persistent는 native stack/final clear를 사용했다. 현재 script를 최초 실행 당시 바이트와 같다고 주장하지 않으며 당시 `points.json`을 우선한다. workspace 해제는 모든 학습 메모리 측정 이후 수행했다.
- 두 자원 수명(thread/stream)을 함께 바꾼 비교다. 각각만 바꾼 기여도나 모든 가능한 lifecycle 문제의 부재를 입증하지 않는다.
- 실패한100명 프로세스는 이미 종료되어 해당13GiB 전체의 allocation snapshot을 소급해 확인할 수 없다. 같은 소스에서 누적을 재현·native 소유자를 확인하고 수명 변경으로 누적을 멈춘 것이 이번 직접 근거다.
- **10명6회 안정은100명 장기 안정의 증명이 아니다.** 인원수의 적정 상한은 이 문제를 수정한 뒤 재측정해야 한다.

이 작업은 학습 결과를 내는 실험이 아닌 메모리 수명 진단이다. Test 정확도를 생성하지 않았으므로 정확도/시간 및 Queue 표준4그림을 새로 만들지 않는다. 실패한 본학습의4그림은 [부분 결과 보고](../01-vgg5-100-partial-results/README.md)에 보존돼 있다.

## 수정 방향과 보존 검사

수정 방향은 **Client/Server별 모델 worker thread와 CUDA stream을 실행 전체 동안 유지**하고, 라운드마다 작업만 전달하는 것이다. 통신 드레인·round 장벽·예외 종료/취소·model version·gradient accumulation의 의미를 유지해야 한다. cuDNN 활성화 정책은 인자를 명시해 별도로 검증해야 한다. `empty_cache()` 반복이나 Client 수 감소로 근본 문제를 해결했다고 판단하지 않는다.

아직 생산 코드에 수정하지 않았다. 적용 후에는 동일 초기화에서 gradient/update 검사, 실제 Mininet100명 다중라운드의 종료allocated/peak 측정과 정상·예외 종료 검증이 필요하다. 본학습을 자동 재실행하지 않는다.

완료 CPU 감사로 canonical184/동결649/관리11파일, 기존7모델·registry, 실패한 원래 실행의 상태·로그·지표·R21자체 checkpoint 해시가 유지됨을 확인했다. 조회 시 GPU0 78MiB/0%, GPU1 6MiB/0%, CUDA compute process 없음이었다. [보존·원시결과·그림 해시 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1329)를 따른다.

## 재현 명령

아래 CUDA 진단은 각 대상 폴더가 이미 존재하면 덮어쓰지 않고 중단한다. 재실행하려면 새 결과 묶음으로 진단 script를 복사하고 ROOT를 유지해야 한다. GPU busy이면 실행하지 않는다.

```bash
docker exec -w /workspace/HSFL/src \
  -e CUDA_VISIBLE_DEVICES=GPU-7d535c37-129f-638e-71e0-06eeae4751f5 \
  -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=2 \
  hsfl-keepalive python -u results/20261110_vgg5_memory_diagnosis/probe.py \
  --mode persistent --clients 10 --rounds 6
```

`--mode baseline`, `--mode gc`도 지원한다. **완료 기록만 CPU로 재집계**하려면 다음을 사용한다.

```bash
docker exec -w /workspace/HSFL/src -e CUDA_VISIBLE_DEVICES= \
  -e PYTHONDONTWRITEBYTECODE=1 hsfl-keepalive python \
  results/20261110_vgg5_memory_diagnosis/report.py
```
