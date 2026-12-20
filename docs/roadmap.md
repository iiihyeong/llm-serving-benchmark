# LLM Inference Optimization & Scalable Serving: 로드맵

## 0. 프로젝트 정의

**목표**: 제한된 GPU 자원에서 LLM 서빙의 부하 증가에 따른 성능 병목을 측정하고, 그 원인을 이론적으로 설명한다.

**핵심 질문**
1. 왜 일반적인 Transformers 추론 대신 vLLM 같은 서빙 엔진을 사용하는가?
2. 동시 요청이 증가하면 처리량과 응답 시간은 어떻게 변화하는가?
3. GPU를 한 장 더 추가할 때, 모델을 분할하는 방식(TP)과 독립적으로 운영하는 방식(Replica) 중 무엇이 효과적인가?

**실험 환경**

| 항목 | 설정 |
|---|---|
| 모델 | Qwen3-4B |
| 정밀도 | BF16 |
| GPU | RTX 3090 × 2 (각 24GB) |
| GPU 연결 | PCIe (topo: NODE), 활성화된 NVLink 없음 |
| GPU P2P | 미지원 (topo -p2p r: CNS) |
| CPU / RAM 할당 | 30코어 / 120GiB (cgroup 기준) |
| 드라이버 | 550.107.02 (CUDA 12.4) |
| 추론 엔진 | vLLM 0.32.0 (cu129) |
| PyTorch | 2.13.0+cu129 |
| Python | 3.12 (venv: /root/venv-cu129) |
| 모델 캐시 | /root/hf_cache |
| FlashInfer Sampler | `VLLM_USE_FLASHINFER_SAMPLER=0`으로 비활성화 |
| GPU 사용 마감 | 12/31 (VESSL 종료) |

---

## Phase 1. 이론과 환경 구축 (12/19-21)

| 날짜 | 학습 및 작업 | 상태 |
|---|---|---|
| 12/19 | FP32, FP16, BF16, INT, 양자화 기본 원리 | 완료 |
| 12/19 | CPU, GPU, RAM, VRAM, CUDA | 완료 |
| 12/19 | Compute-bound, Memory-bound, Roofline Model | 완료 |
| 12/19 | Prefill, Decoding, KV Cache, GQA | 완료 |
| 12/19 | VESSL 조사, vLLM 설치, 단일 GPU 추론 검증 | 완료 |
| 12/20 | TP 2장 추론 검증 | 예정 |
| 12/20 | GitHub 레포 생성, docs/env.md, docs/roadmap.md 작성 | 예정 |
| 12/21 | Static Batching, Continuous Batching | 예정 |
| 12/21 | PagedAttention, Prefix Caching, Chunked Prefill | 예정 |
| 12/21 | TP, All-reduce, Pipeline Parallelism, Replica | 예정 |
| 12/21 | 측정 지표, 부하 생성 방식(concurrency vs request rate), 실험 가설 확정 | 예정 |

**산출물**: 실험 환경 구축 완료, 이론 학습, 실험 설계 초안

---

## Phase 2. 측정 도구 및 서빙 환경 구축 (12/22-27, 인턴 지원서 작성 우선)

### 2.1 기본 API 서버
- vLLM의 OpenAI-compatible API 서버 실행
- 요청과 스트리밍 응답 확인

### 2.2 부하 생성기 (직접 구현할 핵심 코드)
- N개의 동시 요청 유지
- 비동기 요청 전송
- 요청별 시작 시각, 첫 생성 토큰 수신 시각, 종료 시각 기록
- 요청별 입력 및 출력 토큰 수 기록
- 실패 요청 기록
- CSV 저장
- **검증**: 동일한 조건에서 vLLM 내장 벤치마크 결과와 비교

### 2.3 Gateway
두 GPU에 독립적인 vLLM 서버를 실행하고 요청을 분배한다.

```
            Load Generator
                  ↓
               Gateway
             ↙         ↘
      vLLM Server     vLLM Server
         GPU 0           GPU 1
```

**최소 구현 기능**
- Round-robin 요청 분배
- **스트리밍 응답 전달** (처음부터 지원. 없으면 Replica 환경에서 TTFT 측정 불가)
- 요청 실패 처리

Timeout 정책, 동시 요청 제한, 모니터링은 나중에 구현한다.

**산출물**: 실험에 재사용할 수 있는 부하 생성기, Gateway, 검증 로그

---

## Phase 3. 본실험 (12/28-30, 12/31 백업 및 예비일)

### 실험 0. 파일럿
본실험 전에 다음 조건을 결정하고 고정한다.
- 입력 및 출력 길이 (출력 길이 고정을 위해 `ignore_eos=True` 또는 `min_tokens` 사용)
- 동시 요청 수
- 반복 횟수
- Warm-up 방식
- Prefix Caching 설정
- Sampling 설정
- Latency 평가 기준 (T1, T2)

### 실험 1. Transformers vs vLLM
**질문**: 서빙 엔진을 사용하는 이유는 무엇인가?

| 비교 대상 | 측정 항목 |
|---|---|
| Hugging Face Transformers | 생성 속도, 메모리, 처리량 |
| vLLM | 생성 속도, 메모리, 처리량 |

동일한 GPU, 모델, 정밀도, 워크로드를 사용한다. Transformers의 배치 처리 방식을 명시한다.

### 실험 2. 부하 증가에 따른 성능 변화 (핵심)
**질문**: 동시 요청이 증가하면 처리량은 언제 포화되고, 지연 시간은 어떻게 증가하는가?

| 독립 변수 | 조건 예시 |
|---|---|
| 동시 요청 수 | 1, 2, 4, 8, 16, 32 |
| 입력 길이 | 짧은 입력 / 긴 입력 |
| 요청 구성 | 동일 길이 / 혼합 길이 |

**측정 지표**: 전체 Throughput, TTFT, TPOT, E2E Latency, P50/P95 Latency, VRAM 사용량, 요청 실패율

동시 요청 수를 고정하는 실험이므로, 특정 도착률로 요청을 발생시키는 실험과 구분한다.

### 실험 3. GPU 활용 전략 비교 (핵심)
**질문**: 동일한 GPU 두 장을 어떻게 사용해야 효과적인가?

| 방식 | GPU 0 | GPU 1 |
|---|---|---|
| Single | 전체 모델 | 미사용 |
| Tensor Parallelism | 모델 분할 | 모델 분할 |
| Replica | 전체 모델 | 전체 모델 |

**측정 지표**: 시스템 전체 Throughput, GPU당 Throughput, TTFT/TPOT/E2E Latency, P95 Latency, GPU별 VRAM 사용량

**TP 대안**: TP가 정상 실행되지 않으면 실패 원인과 환경 제약(P2P 미지원 등)을 기록하고, Single과 Replica 비교를 먼저 완성한다.

Pipeline Parallelism은 학습 범위에 포함하되 본실험 필수 항목에서는 제외한다.

### 품질 검증
Single, TP, Replica에서 모델 출력의 정상 여부와 기본 태스크 성능을 소규모 고정 데이터셋으로 확인한다.

### 공통 통제 조건

| 항목 | 설정 |
|---|---|
| 모델 | Qwen3-4B, 동일 체크포인트 |
| 정밀도 | BF16 |
| 요청 목록 | 동일한 고정 파일 |
| 입력 및 출력 길이 | 실험 조건별 고정 (`ignore_eos` 사용) |
| Temperature | 0 |
| Thinking | 비활성화 |
| Prefix Caching | 비활성화 |
| Warm-up | 사전 정의 |
| 반복 횟수 | 파일럿 이후 고정 |

**백업 목표**: 코드와 원시 데이터(CSV) 12/30까지 GitHub에 백업, 12/31은 예비일

---

## Phase 4. 분석 및 프로젝트 정리 (2027년 1월)

- 1/1-1/8: 크래프톤 AI Fellowship 시험(1/9) 준비 우선
- 1/10 이후: 실험 결과 분석 및 문서화

**산출물**
- 동시 요청 수에 따른 Throughput 그래프
- 동시 요청 수에 따른 P95 Latency 그래프
- Single / TP / Replica 성능 비교
- 결과에 대한 이론적 설명
- 재현 가능한 실행 스크립트
- GitHub README

여유가 있으면 Gateway에 Timeout, 동시 요청 제한, 모니터링을 추가하고 Docker로 패키징한다 (Docker는 노트북에서).

---

## Phase 5. 확장 실험 (선택)

**시작 조건**: 핵심 GPU 실험(실험 2, 3)과 원시 데이터 백업이 끝나면 시작 가능 (1월 분석과 문서화를 기다릴 필요 없음)

| 우선순위 | 확장 실험 | 질문 |
|---|---|---|
| 1 | Weight Quantization | BF16, INT8, INT4에서 속도, 메모리, 품질은 어떻게 달라지는가? |
| 2 | KV Cache Quantization | 긴 컨텍스트의 메모리 병목을 완화할 수 있는가? |
| 3 | Prefix Caching | 공유되는 입력이 많을 때 TTFT가 얼마나 개선되는가? |
| 4 | Eager vs CUDA Graph | 실행 방식에 따른 성능 차이는 무엇인가? |
| 5 | Request Rate 실험 | 요청 도착률 증가에 따른 대기열과 포화 현상은 어떠한가? |
| 6 | CPU/iGPU 추론 | 저자원 환경에서 어느 정도의 추론 성능을 확보할 수 있는가? |

- 실행 전 RTX 3090과 vLLM이 지원하는 양자화 포맷과 커널을 확인하고 비교 조건을 정한다.
- 12/31 이후에는 Slurm(1/18 오픈 예정) 또는 클라우드 GPU가 필요하다.
- 다른 GPU 환경에서 실험한다면 BF16 기준선도 그 환경에서 다시 측정한다.

---

## 최소 성공 기준

| 우선순위 | 결과물 |
|---|---|
| 필수 | 직접 구현하고 검증한 부하 생성기 |
| 필수 | 실험 2: 부하 증가에 따른 처리량과 지연 분석 |
| 필수 | 실험 3: GPU 활용 전략 비교 |
| 필수 | 실험 결과를 이론으로 설명하는 README |
| 권장 | 실험 1: Transformers vs vLLM |
| 선택 | 양자화 및 기타 최적화 실험 |

12월 31일까지는 GPU가 필요한 작업에 집중하고, 분석과 문서 작성은 1월로 미룬다.
