# SFL 논문들의 네트워크 이질성 설정 조사

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


작성일: 2026-11-14 (Asia/Seoul)

사용자는 저속 Client의 대역폭을 정하기 전에 다른 논문이 서로 다른 네트워크 환경을 어떻게 구성했는지 조사하도록 지시했다. **속도 변경 구현은 중지했다.** 직전 `20261114_slow_uplink_10x`에는 기존 소스 사본과 base 입력만 생성됐으며,664파일 SHA가 원본과 같고 네트워크 변경/새 학습은 없다. [중지 상태 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1651)를 보존한다. 기존 GPU0 결과와 GPU1 별도 실험은 변경하지 않았다.

Exa 검색10회·요청 검색결과55건을5개 관점으로 탐색했다. 중복 결과를 논문 단위로 합쳐7편의 원문 네트워크 모델/실험 설정을 대조했고,2편은 정량 설정이 미확인인 후보로 구분했다. 아래 수치는 링크한 특정 버전 기준이며 논문과 공개 코드의 완전한 재현을 주장하지 않는다. 구조화된 수치는 [papers.json — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1652)에 저장했다.

## 원문에서 확인한 설정

| 논문·근거 위치 | 네트워크 수치 | 서로 다른 환경을 구성한 방법 | 해석 시 주의 |
|---|---|---|---|
| [HASFL v1](https://arxiv.org/html/2506.08426v1), §VII-A·TableI | Client UL Uniform[75,80]Mbps, DL Uniform[360,380]Mbps. 서버 간도[360,380]Mbps | Client별 rate 분포를 지연 모델에 사용 | 기본 Client20명. 인용한 설정에는 별도 저속20% 그룹이 없고, 링크 재추출 주기도 명확히 적혀 있지 않다. |
| [AdaptSFL v2](https://arxiv.org/html/2403.13101v2), §VII-A·TableII | Client UL Uniform[75,80]Mbps, DL370Mbps. 서버 간400Mbps | Client 연산 성능과 UL이 **매 training round 변동** | 대역폭 범위 자체는 좁지만 시간 변화를 준다. 기존 HSFL 실행의 Client별 고정 추출과 같지 않다. |
| [PiPar v2](https://arxiv.org/html/2302.12803v2), §V-A·§V-F3 | UL/DL: 4G **10/25**,4G+ **20/40**,Wi-Fi **50/50Mbps** | 네트워크 프로필별 비교. 별도 변동 실험에서는 프로필을1~60분 간격으로 제어해 전환 | 위 세 속도가 같은 실행의80/20 Client 혼합이라는 근거는 없다. §V-F1의 이질 장치는 절반의 CPU를1.2GHz→600MHz로 줄인 구성이다. |
| [FedOptima v2](https://arxiv.org/html/2504.13850v2), §5.2·불안정 환경 절 | 기본 TestbedA50Mbps/B100Mbps. 불안정 환경 A Uniform[25,50],B Uniform[50,100]Mbps | 각 Client 상태를 **10분마다** 바꾸고 연결 유지 Client의 대역폭을 무작위 재설정. dropout확률p∈[0,.5]도 별도 실험 | A/B는 서로 다른 하드웨어 Testbed이며 동일 실행의 빠른/느린 그룹이 아니다. 인용 본문은 bandwidth를 UL/DL로 나눠 수치화하지 않는다. |
| [ParallelSFL v1](https://arxiv.org/html/2410.01256v1), 실험 설정의 System Heterogeneity/For Communication | 실제 관측 처리율 **1~30Mb/s**,iperf3 측정 | Jetson80대를20대씩4그룹으로 나눠 Wi-Fi 공유기에서 **2/8/14/20m**에 배치. 채널 잡음과 장치 경쟁으로 학습 중 변동 | 같은 시스템 내 공간적 차이와 시간 변화가 공존한다.1~30은 관측 범위이며 Uniform[1,30]으로 설정했다는 뜻이 아니다. |
| [Accelerating SFL over Wireless Networks v1](https://arxiv.org/html/2310.15584v1), Eq9·§IV-A | 공유 총 대역폭 **20MHz**,장치 송신전력10dBm | 거리/경로손실/페이딩·할당 대역폭 비율로 각 Client 전송률을 계산. 기본20명 | 고정 Mbps를 독립 할당하는 대신 무선 채널과 공유 자원을 모델링한다.20MHz는20Mbps가 아니다. |
| [HSFL v1](https://arxiv.org/html/2411.13907v1), Eq7–8·§V-A | 총 **10MHz**,10 subchannels,Client 송신전력[1,10]W | OFDMA/TDD·subchannel/power/channel gain으로 UL/DL 전송률을 산정 | 기기 이질성은 연산 성능·송신전력 차이로도 평가한다. 고정 저속 그룹의 Mbps 값으로 그대로 치환할 수 없다. |

HASFL의 두 링크 범위는 [PDF TableI](https://arxiv.org/pdf/2506.08426v1)에서도 확인했고, AdaptSFL의 매round 변화와 TableII는 [해당 버전 PDF](https://arxiv.org/pdf/2403.13101v2)로 대조했다. PiPar의 네트워크 이름은 논문이 사용한 실험 프로필 명칭이며 실제4G/Wi-Fi의 보편적 보장 속도라고 주장하지 않는다.

## 지금 실험과 연결하면

네트워크 이질성을 다음처럼 구분해야 한다.

1. **Client 사이 차이:** 같은 라운드에 어떤 Client는 낮은 처리율, 어떤 Client는 높은 처리율을 갖는다. ParallelSFL의 거리별 실기기 배치가 명확한 예다.
2. **시간에 따른 변화:** 같은 Client의 자원이 round 또는분 단위로 바뀐다. AdaptSFL과 FedOptima의 변동 실험이 해당한다.
3. **환경별 비교:** 같은 시스템 전체를4G/4G+/Wi-Fi 프로필로 각각 평가한다. 이것만으로 한 실행 안의 저속 Client 비율이 정해지지는 않는다.
4. **무선 자원 모델:** 채널·거리·송신전력·공유 주파수 할당으로 Mbps를 계산한다. 독립 링크를 직접 가정하는 현재 가상 실행기에 적용하려면 공유 자원 경합까지 별도로 설계해야 한다.

우리 완료 실험은 전원 UL75~80/DL360~380Mbps를 seed42로 Client별 한 번 추출하고 전 라운드에 고정했다. 이는 HASFL에서 가져온 수치 범위에 우리의 고정 정책을 더한 조건이다. **저속20명과 빠른80명 사이에 대역폭 등급 차이를 만든 조건은 아니다.** AdaptSFL의 round별 변동도 재현하지 않았다. SD10% 역할의20명은 그대로였지만 네트워크 하위20%로 선정된 것이 아니다. [전체 SD·링크 감사 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1653).

따라서 앞서 제안한 저속 UL7.5~8Mbps는 원문에서 그대로 가져온 설정이 아니라, 기존75~80에서10배 차이를 주자는 우리의 설계안이었다. 지금은 중지 상태이며 채택된 새 실험 조건이 아니다.

문헌에 수치 근거가 있는 후보는 PiPar의10/25·20/40·50/50Mbps 세 프로필이다. 예를 들어50/50을 일반 그룹,10/25를 저속 그룹으로 **동시에 배치하는 실험**을 설계할 수는 있지만, 이 혼합 방식·그룹 비율·고정 여부는 우리가 추가로 정해야 한다. 이를 PiPar가80/20 혼합을 사용했다고 설명하면 안 된다. ParallelSFL에 가깝게 하려면 Client별로 더 넓은 처리율 차이와 시간 변동 또는 실제 trace를 명시적으로 다루는 편이 맞다.

네트워크 숫자만 이식해서 같은 실험이라고 할 수는 없다. Model/cut/배치 크기에 따라 SD/Gradient bytes가 달라지고, 전송시간은 `payload bits / effective rate`로 변한다. 업로드만 바꿀지 다운로드도 바꿀지, shared bottleneck·RTT·손실을 추가할지와 링크 변동 주기를 명세에 분리해야 한다. 논문이 명시하지 않은 RTT/손실/그룹 비율은 추정해 채우지 않았다. 느린 UL은 작업 도착을 늦출 수 있으므로, 서버에 작업이 지속적으로 쌓이는 조건과도 구분한다.

## 정량 값을 보류한 후보

- [DASFL, IJCAI2026](https://ijcai.org/proceedings/2026/499): §4.1에서3단계 연산 성능·poor/good 네트워크 그룹과 round별 자원 변화를 설명한다. 구체 범위는 AppendixB로 넘기지만 접근한 원문에서 그 부록의 정확 Mbps/그룹 비율을 확인하지 못했다. 그림의4~8Mbps 축을 실험 분포로 간주하지 않았다.
- [Performance Observations from SFL on Heterogeneous Devices & Networks, NOMS2025](https://doi.org/10.1109/NOMS57970.2025.11073580): 서지 정보·초록에서 이질 네트워크 실험을 확인했지만 정확한 bandwidth 조건을 확보하지 못해 정량 표에서 제외했다.

이는 논문에 수치가 없다는 단정이 아니라 이번 조사에서 검증하지 못한 범위다. 저속 그룹의 비율·bandwidth 분포를 선택하기 전에 위 차이를 반영해야 하며, 이번 조사로 새 링크 설정이나 학습을 자동 시작하지 않았다.
