"""본실험 실행 스크립트 (조건은 docs/experiment_plan.md 참고)

사용법
  python scripts/run_experiment.py pilot        # 파일럿: 실험 A 1블록 + 실험 B 1쌍
  python scripts/run_experiment.py A --block 1  # 실험 A의 블록 하나
  python scripts/run_experiment.py B            # 실험 B의 5쌍

이미 끝난 조건은 건너뛰므로, 중간에 끊기면 같은 명령을 다시 실행하면 된다.
"""
import argparse
import datetime
import gzip
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL = "Qwen/Qwen3-4B"
OUTPUT_LEN = 128

# 전체 동시 요청 수(C) -> 회차당 요청 수
REQUESTS = {1: 50, 2: 100, 4: 100, 8: 200, 16: 160, 32: 320, 64: 640}

# 구성 -> 서버 목록 (사용할 GPU, 포트)
SERVERS = {
    "single": [("0", 8000)],
    "tp2": [("0,1", 8000)],
    "replica": [("0", 8000), ("1", 8001)],
}

# 블록 -> 구성 순서. 홀수 블록은 C를 작은 값부터, 짝수 블록은 큰 값부터 측정한다.
BLOCKS = {
    1: ["single", "tp2", "replica"],
    2: ["tp2", "replica", "single"],
    3: ["replica", "single", "tp2"],
    4: ["single", "replica", "tp2"],
    5: ["tp2", "single", "replica"],
}

MIN_OVERLAP = 0.8   # 실험 A: 두 벤치마크가 함께 실행된 구간의 최소 비율
MAX_TRIES = 3       # 제외 조건에 걸렸을 때 최대 시도 횟수

VLLM = os.environ.get("VLLM_BIN") or str(Path(sys.executable).parent / "vllm")
ENV = {**os.environ, "VLLM_USE_FLASHINFER_SAMPLER": "0"}
ENV.setdefault("HF_HOME", "/root/hf_cache")


def log(msg):
    print(f"[{datetime.datetime.now():%m-%d %H:%M:%S}] {msg}", flush=True)


def record(out, **info):
    """실행 기록을 한 줄씩 남긴다."""
    info["time"] = datetime.datetime.now().isoformat(timespec="seconds")
    with open(out / "runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(info, ensure_ascii=False) + "\n")


# ---------- 서버 ----------

def is_healthy(port):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        return opener.open(f"http://127.0.0.1:{port}/health", timeout=2).status == 200
    except OSError:
        return False


def gpu_memory_used():
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True).stdout
    return [int(x) for x in out.split()]


def wait_gpu_free(timeout=120):
    end = time.time() + timeout
    while time.time() < end:
        if max(gpu_memory_used()) < 1000:
            return
        time.sleep(2)
    raise RuntimeError("GPU 메모리가 비지 않습니다. nvidia-smi로 남은 프로세스를 확인하세요.")


def start_servers(config, out):
    wait_gpu_free()
    procs = []
    try:
        for gpus, port in SERVERS[config]:
            if is_healthy(port):
                raise RuntimeError(f"포트 {port}에 이미 서버가 떠 있습니다. 먼저 꺼 주세요.")
            cmd = [VLLM, "serve", MODEL, "--port", str(port),
                   "--max-model-len", "2048", "--gpu-memory-utilization", "0.8",
                   "--no-enable-prefix-caching"]
            if config == "tp2":
                cmd += ["--tensor-parallel-size", "2"]
            record(out, event="server", config=config, gpus=gpus, cmd=" ".join(cmd))
            logfile = open(out / "logs" / f"server_{config}_{port}.log", "a")
            procs.append(subprocess.Popen(
                cmd, env={**ENV, "CUDA_VISIBLE_DEVICES": gpus},
                stdout=logfile, stderr=subprocess.STDOUT, start_new_session=True))

        log(f"{config}: 서버 준비 중 (1-2분)")
        end = time.time() + 600
        for (_, port), proc in zip(SERVERS[config], procs):
            while not is_healthy(port):
                if proc.poll() is not None or time.time() > end:
                    raise RuntimeError(f"{config} 서버가 뜨지 않았습니다. {out}/logs를 확인하세요.")
                time.sleep(2)
        return procs
    except BaseException:
        stop_servers(procs)
        raise


def stop_servers(procs):
    for sig, wait in [(signal.SIGINT, 40), (signal.SIGTERM, 20), (signal.SIGKILL, 10)]:
        for p in procs:
            try:
                os.killpg(p.pid, sig)
            except ProcessLookupError:
                pass
        end = time.time() + wait
        while time.time() < end and any(p.poll() is None for p in procs):
            time.sleep(1)
        if all(p.poll() is not None for p in procs):
            break
    # 부모가 먼저 끝나고 남은 자식 프로세스 정리
    for p in procs:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


# ---------- 벤치마크 ----------

def start_client(port, concurrency, requests, input_len, seed, logfile, save_to=None):
    cmd = [VLLM, "bench", "serve", "--model", MODEL, "--port", str(port),
           "--dataset-name", "random", "--random-input-len", str(input_len),
           "--random-output-len", str(OUTPUT_LEN), "--ignore-eos",
           "--temperature", "0", "--seed", str(seed),
           "--num-prompts", str(requests), "--max-concurrency", str(concurrency),
           "--percentile-metrics", "ttft,tpot,itl,e2el", "--metric-percentiles", "50,95",
           "--disable-tqdm"]
    if save_to:
        cmd += ["--save-result", "--save-detailed",
                "--result-dir", str(save_to.parent), "--result-filename", save_to.name]
    return subprocess.Popen(cmd, env=ENV, stdout=logfile, stderr=subprocess.STDOUT)


def run_clients(clients, out, name, delay=0):
    """벤치마크 여러 개를 동시에 실행하고 모두 끝날 때까지 기다린다.
    delay: 첫 번째를 시작한 뒤 다음을 시작하기까지 기다리는 시간(초)"""
    procs = []
    try:
        with open(out / "logs" / f"{name}.log", "a") as logfile:
            for i, c in enumerate(clients):
                if i > 0:
                    time.sleep(delay)
                procs.append(start_client(**c, logfile=logfile))
            return all([p.wait(timeout=1800) == 0 for p in procs])
    except subprocess.TimeoutExpired:
        return False
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()


def span(path):
    """결과 파일에서 (실패 수, 첫 요청 시작, 마지막 요청 종료)를 구한다."""
    d = json.loads(path.read_text())
    ends = [s + l for s, l in zip(d["start_times"], d["latencies"])]
    return d["failed"], min(d["start_times"]), max(ends)


def check_A(paths):
    spans = [span(p) for p in paths]
    if any(s[0] for s in spans):
        return "실패한 요청 있음"
    both = min(s[2] for s in spans) - max(s[1] for s in spans)
    total = max(s[2] for s in spans) - min(s[1] for s in spans)
    if both / total < MIN_OVERLAP:
        return f"함께 실행된 구간이 {both / total:.0%}"
    return None


def check_B(paths):
    background, target = [span(p) for p in paths]
    if background[0] or target[0]:
        return "실패한 요청 있음"
    if background[1] > target[1] or background[2] < target[2]:
        return "함께 들어오는 요청이 측정 대상을 모두 덮지 못함"
    return None


def measure(name, clients, out, check, delay=0):
    """워밍업 후 측정한다. 제외 조건에 걸리면 원본을 남기고 다시 측정한다."""
    paths = [out / f"{name}_{c.pop('tag')}.json" for c in clients]
    if all(Path(f"{p}.gz").exists() for p in paths):
        log(f"{name}: 이미 있음, 건너뜀")
        return

    warm_total = max(10, 2 * sum(c["concurrency"] for c in clients))
    warm = [{**c, "requests": -(-warm_total // len(clients)), "seed": c["seed"] + 5000}
            for c in clients]

    for attempt in range(1, MAX_TRIES + 1):
        run_clients(warm, out, f"warmup_{name}")
        began = time.time()
        ok = run_clients([{**c, "save_to": p} for c, p in zip(clients, paths)], out, name, delay)
        if ok and all(p.exists() for p in paths):
            reason = check(paths)
        else:
            reason = "벤치마크 오류"
        record(out, event="run", name=name, attempt=attempt, seconds=round(time.time() - began),
               clients=clients, excluded=reason)
        for p in paths:
            if p.exists():
                target = p if reason is None else p.with_name(f"{p.stem}_excluded{attempt}.json")
                with open(p, "rb") as src, gzip.open(f"{target}.gz", "wb") as dst:
                    shutil.copyfileobj(src, dst)
                p.unlink()
        if reason is None:
            log(f"{name}: 완료 ({time.time() - began:.0f}초)")
            return
        log(f"{name}: 제외하고 다시 측정 ({reason})")
    raise RuntimeError(f"{name}: {MAX_TRIES}번 모두 제외됨. {out}/logs를 확인하세요.")


# ---------- 실험 ----------

def experiment_A(block, out, seed):
    levels = sorted(REQUESTS, reverse=(block % 2 == 0))
    for config in BLOCKS[block]:
        servers = start_servers(config, out)
        try:
            ports = [port for _, port in SERVERS[config]]
            for c in levels:
                if c == 1 and config == "replica":
                    continue
                n = 1 if c == 1 else 2          # C=1만 벤치마크 1개
                clients = [dict(tag=f"client{i + 1}", port=ports[i % len(ports)],
                                concurrency=c // n, requests=REQUESTS[c] // n,
                                input_len=512, seed=seed + 100 * i) for i in range(n)]
                measure(f"{config}_c{c:02d}", clients, out, check_A)
        finally:
            stop_servers(servers)


def experiment_B(pairs, out, seed):
    servers = start_servers("single", out)
    try:
        for pair in range(1, pairs + 1):
            conditions = [("short", 128), ("long", 1024)]
            if pair % 2 == 0:
                conditions.reverse()
            for label, background_len in conditions:
                clients = [
                    dict(tag="background", port=8000, concurrency=8, requests=320,
                         input_len=background_len, seed=seed + 100 + pair),
                    dict(tag="target", port=8000, concurrency=8, requests=200,
                         input_len=128, seed=seed + pair),
                ]
                measure(f"mix_{label}_p{pair}", clients, out, check_B, delay=10)
    finally:
        stop_servers(servers)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", choices=["pilot", "A", "B"])
    parser.add_argument("--block", type=int, choices=list(BLOCKS))
    args = parser.parse_args()
    if args.experiment == "A" and args.block is None:
        parser.error("실험 A는 --block이 필요합니다")

    folder = {"pilot": "pilot", "A": f"main/A_block{args.block}", "B": "main/B"}[args.experiment]
    out = ROOT / "results" / folder
    (out / "logs").mkdir(parents=True, exist_ok=True)

    # 세션 정보와 GPU 상태 기록
    with open(out / "session.txt", "a") as f:
        f.write(f"\n===== {datetime.datetime.now()} =====\n")
        f.flush()
        for cmd in (["nvidia-smi"], ["nvidia-smi", "topo", "-m"], ["nvidia-smi", "topo", "-p2p", "r"]):
            subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    gpu_csv = open(out / "gpu.csv", "a")
    monitor = subprocess.Popen(
        ["nvidia-smi", "--query-gpu=timestamp,index,temperature.gpu,clocks.sm,power.draw,"
         "clocks_throttle_reasons.active", "--format=csv", "-l", "5"],
        stdout=gpu_csv, stderr=subprocess.STDOUT)

    began = time.time()
    try:
        if args.experiment == "pilot":
            experiment_A(1, out, seed=9000)
            log(f"실험 A 1블록: {(time.time() - began) / 60:.0f}분")
            experiment_B(1, out, seed=9000)
        elif args.experiment == "A":
            experiment_A(args.block, out, seed=args.block)
        else:
            experiment_B(5, out, seed=0)
        log(f"전부 끝남. 총 {(time.time() - began) / 60:.0f}분. 결과: {out}")
    finally:
        monitor.terminate()


if __name__ == "__main__":
    # kill 신호를 받아도 finally가 실행되어 서버를 정리하도록 한다
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    main()
