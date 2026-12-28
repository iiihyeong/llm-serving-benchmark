"""추가 실험 C, D 실행 스크립트 (조건은 docs/experiment_cd.md 참고)

사용법
  python scripts/run_cd.py pilot   # 기본 설정 확인 + C와 D의 일부 조건 1회
  python scripts/run_cd.py main    # 실험 C 5회, 이어서 실험 D 5회
  python scripts/run_cd.py C       # 실험 C만
  python scripts/run_cd.py D       # 실험 D만

이미 끝난 조건은 건너뛰므로, 중간에 끊기면 같은 명령을 다시 실행하면 된다.
단, 한 회차 도중에 워크스페이스나 GPU가 바뀌었으면 그 회차는 이어서 측정하지 않는다.

요청을 보내고 저장하는 부분은 run_experiment.py(동시 요청 수 고정)와
run_b2.py(정해진 시각에 도착)를 그대로 가져다 쓴다.
"""
import argparse
import json
import re
import signal
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
from datetime import datetime

import run_b2
import run_experiment as base
from run_experiment import ENV, MODEL, ROOT, VLLM, GpuMonitor, check_session, log, record

PORT = 8000

# 실험 C: 한 스텝에 처리하는 토큰 수의 상한(max_num_batched_tokens)
BUDGETS = [512, 1024, 2048, 4096]
TRACE_CONDITIONS = ["before_long", "apart_long", "random_long"]   # B2의 요청 목록을 그대로 쓴다
THROUGHPUT_C = 64                                                 # 처리량은 동시 요청 수를 고정해서 잰다

# 회차마다 측정하는 순서 (BUDGETS와 조건 목록에서 몇 번째 것인지).
# 1-4회차에서는 네 가지가 각 자리에 한 번씩 오고, 바로 앞에 오는 것도 매번 다르다.
# 5회차 순서도 미리 정해 둔다.
ORDERS = {1: [0, 1, 3, 2], 2: [1, 2, 0, 3], 3: [2, 3, 1, 0], 4: [3, 0, 2, 1], 5: [2, 0, 3, 1]}

# 실험 D: 전체 동시 요청 수. 요청은 실험 A의 C=64처럼 C의 10배를 보낸다.
LEVELS = [64, 96, 128, 160, 192, 256]

REPS = [1, 2, 3, 4, 5]
PILOT_REP = 90
PILOT_BUDGETS, PILOT_LEVELS = [512, 4096], [128, 256]
MAX_RECORD_GAP = 5           # 서버 상태 기록이 이보다 오래 끊기면 알린다(초)


# ---------- 서버 ----------

def get(path, timeout=5):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return opener.open(f"http://127.0.0.1:{PORT}{path}", timeout=timeout).read().decode()


def start_server(out, label, extra=(), env=None):
    """실험 A, B, B2의 Single 서버와 같은 옵션에 extra만 더해서 실행한다."""
    base.wait_gpu_free()
    if base.is_healthy(PORT):
        raise RuntimeError(f"포트 {PORT}에 이미 서버가 떠 있습니다. 먼저 꺼 주세요.")
    cmd = [VLLM, "serve", MODEL, "--port", str(PORT),
           "--max-model-len", "2048", "--gpu-memory-utilization", "0.8",
           "--no-enable-prefix-caching", *extra]
    logpath = out / "logs" / f"server_{label}_{datetime.now():%m%d_%H%M%S}.log"
    with open(logpath, "w") as f:
        proc = subprocess.Popen(cmd, env={**ENV, "CUDA_VISIBLE_DEVICES": "0", **(env or {})},
                                stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        log(f"{label}: 서버 준비 중 (1-2분)")
        end = time.time() + 600
        while not base.is_healthy(PORT):
            if proc.poll() is not None or time.time() > end:
                raise RuntimeError(f"서버가 뜨지 않았습니다. {logpath}를 확인하세요.")
            time.sleep(2)
        # 토큰 예산에 따라 KV cache 용량이 달라질 수 있으므로 서버 로그에서 읽어 남긴다
        found = re.search(r"GPU KV cache size: ([\d,]+) tokens", logpath.read_text(errors="replace"))
        record(out, event="server", label=label, cmd=" ".join(cmd),
               kv_cache_tokens=int(found[1].replace(",", "")) if found else None)
        return [proc]
    except BaseException:
        base.stop_servers([proc])
        raise


class ServerMonitor:
    """1초마다 서버가 처리 중인 요청 수, 대기 수, KV cache 사용률, preemption 누적 횟수를 남긴다.
    시각은 벤치마크의 요청 시각과 같은 시계(time.perf_counter)를 쓴다.
    이 시계는 워크스페이스를 다시 켜면 달라질 수 있어서 회차마다 파일을 나눈다."""
    METRICS = {"running": "vllm:num_requests_running", "waiting": "vllm:num_requests_waiting",
               "kv_usage": "vllm:kv_cache_usage_perc", "preemptions": "vllm:num_preemptions_total"}

    def __init__(self):
        self.path = None
        self.rows = []
        threading.Thread(target=self._loop, daemon=True).start()

    def save_to(self, folder):
        path = folder / "server_metrics.csv"
        if not path.exists():
            path.write_text("perf_counter," + ",".join(self.METRICS) + "\n")
        self.path = path

    def _loop(self):
        while True:
            try:
                now, text = time.perf_counter(), get("/metrics", timeout=2)
                values = [re.search(rf"^{re.escape(name)}(?:{{.*}})? (\S+)$", text, re.M)
                          for name in self.METRICS.values()]
                if self.path and all(values):
                    with open(self.path, "a") as f:
                        f.write(f"{now:.3f}," + ",".join(v[1] for v in values) + "\n")
                    self.rows.append([now, *(float(v[1]) for v in values)])
            except OSError:
                pass                       # 서버가 꺼져 있는 동안에는 기록하지 않는다
            time.sleep(1)

    def ensure(self):
        """서버 상태가 기록되고 있는지 확인한다. 30초 동안 기록이 없으면 측정하지 않고 멈춘다."""
        end = time.time() + 30
        while not self.rows or time.perf_counter() - self.rows[-1][0] > MAX_RECORD_GAP:
            if time.time() > end:
                raise RuntimeError("서버 상태(/metrics)가 기록되지 않습니다. 항목 이름이 바뀌었는지 확인하세요: "
                                   + ", ".join(self.METRICS.values()))
            time.sleep(1)

    def report(self, name, since, strict):
        """방금 측정한 동안의 기록을 요약해서 출력한다. 비정상이면 파일럿에서는 멈추고 본측정에서는 알린다."""
        rows = [r for r in self.rows if r[0] >= since]
        times = [since, *(r[0] for r in rows), time.perf_counter()]
        gap = max(b - a for a, b in zip(times, times[1:]))
        running, waiting, usage = (max((r[i] for r in rows), default=0) for i in (1, 2, 3))
        added = rows[-1][4] - rows[0][4] if rows else 0
        log(f"  서버 기록 {len(rows)}개, 최대 간격 {gap:.1f}초 | 처리 중 최대 {running:.0f}, "
            f"대기 최대 {waiting:.0f}, KV 최대 {usage:.0%}, preemption {added:.0f}회")
        if gap > MAX_RECORD_GAP or running == 0 or usage == 0:
            message = f"{name}: 서버 기록이 비정상입니다 (간격이 길거나 처리 중인 요청, KV 사용률이 0)"
            if strict:
                raise RuntimeError(message)
            log(f"주의: {message}")


def check_default(out):
    """옵션을 따로 주지 않았을 때(실험 A, B, B2의 서버) 실제로 적용되는 값을 서버에서 읽는다.
    설정을 보여 주는 개발용 기능을 켜야 하므로 측정에는 쓰지 않는 서버를 따로 실행한다."""
    path = out / "default_scheduler_config.json"
    if path.exists():
        return
    servers = start_server(out, "default", ["--host", "127.0.0.1"], {"VLLM_SERVER_DEV_MODE": "1"})
    try:
        info = json.loads(get("/server_info?config_format=json", timeout=120))
        config = info["vllm_config"]["scheduler_config"]
        path.write_text(json.dumps(config, indent=2, ensure_ascii=False))
        log("기본 설정: " + ", ".join(f"{k}={config.get(k)}" for k in (
            "max_num_batched_tokens", "max_num_seqs", "enable_chunked_prefill", "policy")))
    except (OSError, ValueError, KeyError) as e:
        log(f"주의: 기본 설정을 읽지 못했습니다 ({e!r}). 측정은 계속합니다.")
    finally:
        base.stop_servers(servers)


# ---------- 실험 ----------

def prepare(out, *subfolders):
    for sub in ("logs", *subfolders):
        (out / sub).mkdir(parents=True, exist_ok=True)


def closed_loop(name, concurrency, seed, out, monitor, server_monitor, strict):
    """실험 A와 같은 방식: 벤치마크 2개가 동시 요청 수를 절반씩 맡는다."""
    if all(base.is_complete(out / f"{name}_client{i}.json.gz", 5 * concurrency) for i in (1, 2)):
        log(f"{name}: 이미 있음, 건너뜀")
        return
    server_monitor.ensure()
    since = time.perf_counter()
    clients = [dict(tag=f"client{i + 1}", port=PORT, concurrency=concurrency // 2,
                    requests=10 * concurrency // 2, input_len=512, seed=seed + 100 * i)
               for i in range(2)]
    base.measure(name, clients, out, base.check_A, monitor)
    server_monitor.report(name, since, strict)


def experiment_C(rep, out, pilot, monitor, server_monitor):
    names = TRACE_CONDITIONS + ["throughput"]
    if not pilot:                          # 한 회차 안에서는 예산마다 조건 순서가 같다
        names = [names[i] for i in ORDERS[rep]]
    for budget in PILOT_BUDGETS if pilot else [BUDGETS[i] for i in ORDERS[rep]]:
        folder = out / f"budget_{budget:04d}"
        prepare(folder, "traces")
        servers = start_server(folder, f"budget{budget}", ["--max-num-batched-tokens", str(budget)])
        try:
            for name in names:
                if name == "throughput":
                    closed_loop(f"throughput_r{rep}", THROUGHPUT_C, rep, folder,
                                monitor, server_monitor, strict=pilot)
                else:
                    run_b2.measure(name, rep, folder, monitor)
        finally:
            base.stop_servers(servers)


def experiment_D(rep, out, pilot, monitor, server_monitor):
    servers = start_server(out, "single")
    try:
        for c in sorted(PILOT_LEVELS if pilot else LEVELS, reverse=(rep % 2 == 0)):
            closed_loop(f"single_c{c:03d}", c, rep, out, monitor, server_monitor, strict=pilot)
    finally:
        base.stop_servers(servers)


def run(experiment, top, pilot, monitor, server_monitor):
    for rep in [PILOT_REP] if pilot else REPS:
        out = top / experiment.lower() / f"r{rep}"
        prepare(out)
        check_session(out, strict=True)
        server_monitor.save_to(out)
        measure = experiment_C if experiment == "C" else experiment_D
        measure(rep, out, pilot, monitor, server_monitor)
        log(f"실험 {experiment} {rep}회차 끝남")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["pilot", "main", "C", "D"])
    mode = parser.parse_args().mode
    pilot = mode == "pilot"
    top = ROOT / "results" / "cd" / ("pilot" if pilot else "main")
    prepare(top)
    with open(top / "session.txt", "a") as f:
        f.write(f"\n===== {datetime.now()} =====\n")
        f.flush()
        subprocess.run(["nvidia-smi"], stdout=f, stderr=subprocess.STDOUT)
    monitor, server_monitor = GpuMonitor(top), ServerMonitor()

    began, failed = time.time(), []
    if pilot:
        check_default(top)
    for experiment in ["C", "D"] if mode in ("pilot", "main") else [mode]:
        try:
            run(experiment, top, pilot, monitor, server_monitor)
        except Exception:                  # C에서 오류가 나도 D는 측정한다
            traceback.print_exc()
            failed.append(experiment)
    minutes = (time.time() - began) / 60
    if failed:
        log(f"오류로 멈춘 실험: {', '.join(failed)}. 위 내용을 확인하세요. 총 {minutes:.0f}분")
        sys.exit(1)
    log(f"전부 끝남. 총 {minutes:.0f}분")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    main()
