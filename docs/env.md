# 실행 환경 (VESSL 워크스페이스)

## GPU
- GPU: RTX 3090 x2 (24GB)
- 드라이버: 550.107.02 (CUDA 12.4)
- GPU 연결: `nvidia-smi topo` 결과 NODE, P2P 미지원(CNS), NVLink 없음
- vLLM 로그: P2P 미지원으로 custom all-reduce 비활성화, PYNCCL만 사용

## CPU / 메모리
- CPU/RAM 할당: 30코어 / 120GiB (cgroup)

## 저장소
- `/root`가 100GB 별도 볼륨이며, 워크스페이스를 재시작해도 유지됨

## 소프트웨어
- Python 3.12 venv: `/root/venv-cu129`
- vLLM 0.32.0 (cu129)
- PyTorch 2.13.0+cu129

## 환경 변수
- `HF_HOME=/root/hf_cache`
- FlashInfer Sampler: `VLLM_USE_FLASHINFER_SAMPLER=0`으로 비활성화

## 워크스페이스 제약
- 워크스페이스는 최대 24시간 유지
- 재시작 시 SSH 포트와 GPU 조합이 바뀔 수 있음 → 세션마다 `nvidia-smi topo` 결과를 기록할 것

## 검증
다음 네 가지 모드 모두 정상 생성 확인:
- 단일 GPU, eager
- 단일 GPU, 최적화 모드 (torch.compile + CUDA graph)
- TP=2, eager
- TP=2, 최적화 모드 (torch.compile + CUDA graph)

## 검증 결과

| 구성 | KV cache 토큰 | 2048토큰 기준 최대 동시 요청 | 비고 |
|---|---|---|---|
| Single, eager | 76,768 | 37 | |
| Single, 최적화(compile + CUDA graph) | 73,488 | 36 | |
| TP=2, eager | 211,392 | 103 | custom all-reduce 비활성화, PYNCCL 사용 |
| TP=2, 최적화 | 198,048 | 97 | |

- 공통: gpu_memory_utilization=0.8, max_model_len=2048, BF16
- torch.compile 결과는 /root/.cache/vllm에 캐시됨 (첫 실행 36초, 이후 1초 미만)
