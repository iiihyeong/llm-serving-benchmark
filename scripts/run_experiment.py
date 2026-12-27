"""본실험 실행 스크립트 (조건은 docs/experiment_plan.md 참고)

사용법
  python scripts/run_experiment.py pilot        # 파일럿: 실험 A 1블록 + 실험 B 1쌍
  python scripts/run_experiment.py A --block 1  # 실험 A의 블록 하나
  python scripts/run_experiment.py B            # 실험 B의 5쌍

이미 끝난 조건은 건너뛰므로, 중간에 끊기면 같은 명령을 다시 실행하면 된다.
단, 실험 A는 워크스페이스나 GPU가 바뀌었으면 이어서 측정하지 않는다.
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
import threading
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

# 실험 B의 요청 수 (측정 대상, 함께 들어오는 요청)
B_TARGET, B_BACKGROUND = 200, 320

MAX_START_GAP = 0.1  # 실험 A: 두 벤치마크의 시작 시각 차이 / 전체 구간의 최댓값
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


# ---------- GPU 기록과 세션 확인 ----------

class GpuMonitor:
    """5초마다 GPU 두 장의 상태를 gpu.csv에 남긴다."""
    FIELDS = "timestamp,index,temperature.gpu,clocks.sm,power.draw,clocks_throttle_reasons.active"

    def __init__(self, out):
        self.path = out / "gpu.csv"
        self.last_ok = 0
        if not self.path.exists():
            self.path.write_text(self.FIELDS + "\n")
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            try:
                text = subprocess.run(
                    ["nvidia-smi", f"--query-gpu={self.FIELDS}", "--format=csv,noheader"],
                    capture_output=True, text=True, timeout=20).stdout
                with open(self.path, "a") as f:
                    f.write(text)
                rows = [line.split(", ") for line in text.splitlines()]
                if {r[1] for r in rows if len(r) == 6 and r[2].isdigit()} >= {"0", "1"}:
                    self.last_ok = time.time()
            except (OSError, subprocess.SubprocessError):
                pass                       # last_ok가 갱신되지 않아 ensure에서 걸린다
            time.sleep(5)

    def is_ok(self):
        return time.time() - self.last_ok < 30

    def ensure(self):
        """최근 30초 안에 정상 기록이 없으면 30초 더 기다려 보고, 그래도 없으면 멈춘다."""
        end = time.time() + 30
        while not self.is_ok():
            if time.time() > end:
                raise RuntimeError(f"GPU 상태가 기록되지 않습니다. {self.path}를 확인하세요.")
            time.sleep(1)


def session_id():
    """배정된 GPU와 컨테이너가 켜진 시각. 워크스페이스를 다시 켜면 달라진다."""
    gpus = subprocess.run(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
                          capture_output=True, text=True, check=True).stdout.split()
    boot = next(int(line.split()[1]) for line in open("/proc/stat") if line.startswith("btime"))
    ticks = int(open("/proc/1/stat").read().rsplit(")", 1)[1].split()[19])
    return {"gpus": gpus, "started": round(boot + ticks / os.sysconf("SC_CLK_TCK"))}


def check_session(out, strict):
    path, now = out / "session_id.json", session_id()
    if path.exists():
        before = json.loads(path.read_text())
        if before["gpus"] != now["gpus"] or abs(before["started"] - now["started"]) > 10:
            if strict:
                raise RuntimeError(
                    "이 블록은 다른 세션에서 시작됐습니다. 이어서 측정하지 않습니다.\n"
                    f"기존 폴더의 이름을 바꾸고 처음부터 다시 실행하세요:\n  mv {out} {out}_incomplete")
            log("주의: 이전 실행과 세션이나 GPU가 다릅니다. 기록을 남기고 이어서 측정합니다.")
    record(out, event="session", **now)
    path.write_text(json.dumps(now))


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
    # 끝나는 시각은 GPU마다 속도가 달라 어긋날 수 있으므로 시작 시각만 확인한다
    gap = max(s[1] for s in spans) - min(s[1] for s in spans)
    total = max(s[2] for s in spans) - min(s[1] for s in spans)
    if gap / total > MAX_START_GAP:
        return f"시작 시각 차이가 전체 구간의 {gap / total:.0%}"
    return None


def check_B(paths):
    background, target = [span(p) for p in paths]
    if background[0] or target[0]:
        return "실패한 요청 있음"
    if background[1] > target[1] or background[2] < target[2]:
        return "함께 들어오는 요청이 측정 대상을 모두 덮지 못함"
    return None


def is_complete(path, requests):
    """압축된 결과 파일이 정상적으로 읽히고 요청 수가 맞는지 확인한다."""
    try:
        with gzip.open(path, "rt") as f:
            d = json.load(f)
        return d["failed"] == 0 and len(d["start_times"]) == requests
    except (OSError, EOFError, ValueError, KeyError):
        return False


def free_name(path, label):
    """기존 파일을 덮어쓰지 않도록 비어 있는 번호를 찾는다. 예: ..._excluded1.json.gz"""
    i = 1
    while (new := path.with_name(f"{path.stem}_{label}{i}.json.gz")).exists():
        i += 1
    return new


def compress(path, target):
    """임시 파일에 먼저 쓰고 이름을 바꿔, 도중에 끊겨도 반쪽 파일이 남지 않게 한다."""
    tmp = Path(f"{target}.tmp")
    with open(path, "rb") as src, gzip.open(tmp, "wb") as dst:
        shutil.copyfileobj(src, dst)
    tmp.rename(target)
    path.unlink()


def measure(name, clients, out, check, monitor, delay=0):
    """워밍업 후 측정한다. 제외 조건에 걸리면 원본을 남기고 다시 측정한다."""
    paths = [out / f"{name}_{c.pop('tag')}.json" for c in clients]
    finals = [Path(f"{p}.gz") for p in paths]
    if all(is_complete(f, c["requests"]) for f, c in zip(finals, clients)):
        log(f"{name}: 이미 있음, 건너뜀")
        return
    # 이전에 끊긴 실행이 남긴 파일은 지우지 않고 이름을 바꿔 둔다
    for p, f in zip(paths, finals):
        if p.exists():
            compress(p, free_name(p, "interrupted"))
        if f.exists():
            f.rename(free_name(p, "interrupted"))

    warm_total = max(10, 2 * sum(c["concurrency"] for c in clients))
    warm = [{**c, "requests": -(-warm_total // len(clients)), "seed": c["seed"] + 5000}
            for c in clients]

    for attempt in range(1, MAX_TRIES + 1):
        monitor.ensure()
        began = time.time()
        if not run_clients(warm, out, f"warmup_{name}"):
            reason = "워밍업 실패"
        else:
            began = time.time()
            ok = run_clients([{**c, "save_to": p} for c, p in zip(clients, paths)],
                             out, name, delay)
            reason = check(paths) if ok and all(p.exists() for p in paths) else "벤치마크 오류"
        seconds = round(time.time() - began)
        record(out, event="run", name=name, attempt=attempt, seconds=seconds,
               clients=clients, excluded=reason, gpu_log_ok=monitor.is_ok())
        for p, f in zip(paths, finals):
            if p.exists():
                compress(p, f if reason is None else free_name(p, "excluded"))
        if reason is None:
            log(f"{name}: 완료 ({seconds}초)")
            return
        log(f"{name}: 제외하고 다시 측정 ({reason})")
    raise RuntimeError(f"{name}: {MAX_TRIES}번 모두 제외됨. {out}/logs를 확인하세요.")


# ---------- 실험 ----------

def experiment_A(block, out, seed, monitor):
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
                measure(f"{config}_c{c:02d}", clients, out, check_A, monitor)
        finally:
            stop_servers(servers)


def experiment_B(pairs, out, seed, monitor):
    servers = start_servers("single", out)
    try:
        for pair in range(1, pairs + 1):
            conditions = [("short", 128), ("long", 1024)]
            if pair % 2 == 0:
                conditions.reverse()
            for label, background_len in conditions:
                clients = [
                    dict(tag="background", port=8000, concurrency=8, requests=B_BACKGROUND,
                         input_len=background_len, seed=seed + 100 + pair),
                    dict(tag="target", port=8000, concurrency=8, requests=B_TARGET,
                         input_len=128, seed=seed + pair),
                ]
                measure(f"mix_{label}_p{pair}", clients, out, check_B, monitor, delay=10)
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

    check_session(out, strict=(args.experiment == "A"))
    with open(out / "session.txt", "a") as f:
        f.write(f"\n===== {datetime.datetime.now()} =====\n")
        f.flush()
        for cmd in (["nvidia-smi"], ["nvidia-smi", "topo", "-m"], ["nvidia-smi", "topo", "-p2p", "r"]):
            subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    monitor = GpuMonitor(out)

    began = time.time()
    if args.experiment == "pilot":
        experiment_A(1, out, 9000, monitor)
        log(f"실험 A 1블록: {(time.time() - began) / 60:.0f}분")
        experiment_B(1, out, 9000, monitor)
    elif args.experiment == "A":
        experiment_A(args.block, out, args.block, monitor)
    else:
        experiment_B(5, out, 0, monitor)
    log(f"전부 끝남. 총 {(time.time() - began) / 60:.0f}분. 결과: {out}")


if __name__ == "__main__":
    # kill 신호를 받아도 finally가 실행되어 서버를 정리하도록 한다
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    main()
