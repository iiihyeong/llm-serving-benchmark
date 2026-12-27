"""추가 실험 B2 실행 스크립트 (조건은 docs/experiment_b2.md 참고)

사용법
  python scripts/run_b2.py pilot   # 8개 조건을 한 번씩
  python scripts/run_b2.py main    # 8개 조건을 5회

이미 끝난 조건은 건너뛰므로, 중간에 끊기면 같은 명령을 다시 실행하면 된다.
단, 워크스페이스나 GPU가 바뀌었으면 이어서 측정하지 않는다.

서버 실행, GPU 기록, 파일 저장은 본실험의 run_experiment.py를 그대로 가져다 쓴다.
"""
import argparse
import json
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from run_experiment import (ENV, MAX_TRIES, MODEL, OUTPUT_LEN, ROOT, VLLM, GpuMonitor,
                            check_session, compress, free_name, is_complete, log, record,
                            start_servers, stop_servers)

SHORT, LONG = 128, 1024      # 입력 토큰 수

# 도착 시각을 무작위로 뽑는 조건
LEAD_IN = 10                 # 함께 들어오는 요청을 먼저 시작하고 늦게 끝내는 시간(초)
RANDOM_SECONDS = 100         # 측정 대상이 들어오는 시간
RANDOM_RATE = 2              # 두 집단이 각각 1초에 보내는 요청 수

# 8개씩 묶어 정해진 시각에 보내는 조건
WAVES, WAVE_SIZE, WAVE_PERIOD = 10, 8, 5

# 조건 이름 -> (함께 들어오는 요청의 입력 길이, 측정 대상보다 몇 초 뒤에 도착하는지)
CONDITIONS = {
    "random_short": (SHORT, None),
    "random_long": (LONG, None),
    "before_short": (SHORT, -0.03),   # 30ms 먼저
    "before_long": (LONG, -0.03),
    "after_short": (SHORT, 0.03),     # 30ms 나중
    "after_long": (LONG, 0.03),
    "apart_short": (SHORT, 1.0),      # 1초 나중 (측정 대상이 토큰을 생성하는 도중)
    "apart_long": (LONG, 1.0),
}

MAX_LAG = 0.025              # 계획한 시각과 실제 시작 시각의 차이(초)
MAX_LATE_SHARE = 0.05        # 위 값을 넘는 요청의 최대 비율
MIN_GAP = 0.01               # 묶음 조건에서 먼저 온 묶음과 나중에 온 묶음 사이의 최소 간격(초)


def make_trace(name, rep):
    """요청 목록을 만든다. 한 줄이 요청 하나이고 도착 시각 순서로 정렬한다."""
    background_len, offset = CONDITIONS[name]
    if offset is None:
        # 요청 수를 고정하고 시각을 고르게 무작위로 뽑는다(요청 수가 정해진 포아송 도착).
        # seed는 반복 번호만 쓰므로 두 조건의 도착 시각이 같다.
        rng = np.random.default_rng(rep)
        end = LEAD_IN + RANDOM_SECONDS
        target = np.sort(rng.uniform(LEAD_IN, end, RANDOM_RATE * RANDOM_SECONDS))
        background = np.sort(rng.uniform(0, end + LEAD_IN,
                                         RANDOM_RATE * (RANDOM_SECONDS + 2 * LEAD_IN)))
    else:
        starts = 1 + WAVE_PERIOD * np.arange(WAVES)
        target = np.repeat(starts, WAVE_SIZE)
        background = np.repeat(starts + offset, WAVE_SIZE)

    trace = []
    for role, times, length in [("target", target, SHORT), ("background", background, background_len)]:
        for i, t in enumerate(times):
            # hash_ids는 프롬프트를 만드는 번호. 128토큰마다 하나씩 쓰고 요청마다 다르게 한다.
            first = (rep * 1000 + i) * 100 + (50 if role == "background" else 0)
            trace.append({"timestamp": round(float(t), 4), "input_length": length,
                          "output_length": OUTPUT_LEN,
                          "hash_ids": [first + k for k in range(length // SHORT)], "role": role,
                          "wave": None if offset is None else i // WAVE_SIZE})
    return sorted(trace, key=lambda r: r["timestamp"])


def run_bench(trace_path, requests, logpath, save_to=None):
    """vLLM 벤치마크로 요청 목록을 적힌 시각에 맞춰 보낸다. 동시 요청 수는 제한하지 않는다."""
    cmd = [VLLM, "bench", "serve", "--model", MODEL, "--port", "8000",
           "--dataset-name", "timed_trace", "--dataset-path", str(trace_path),
           "--timed-trace-chunk-hash-size", str(SHORT),
           "--num-prompts", str(requests), "--ignore-eos", "--temperature", "0",
           "--percentile-metrics", "ttft,tpot,itl,e2el", "--metric-percentiles", "50,95",
           "--disable-tqdm"]
    if save_to:
        cmd += ["--save-result", "--save-detailed",
                "--result-dir", str(save_to.parent), "--result-filename", save_to.name]
    with open(logpath, "a") as f:
        # PYTHONHASHSEED를 고정해야 같은 hash_ids에서 같은 프롬프트가 나온다
        proc = subprocess.Popen(cmd, env={**ENV, "PYTHONHASHSEED": "0"},
                                stdout=f, stderr=subprocess.STDOUT)
        try:
            return proc.wait(timeout=600) == 0
        except subprocess.TimeoutExpired:
            return False
        finally:
            if proc.poll() is None:
                proc.kill()


def wave_gaps(name, trace, start):
    """묶음마다 먼저 와야 하는 쪽의 마지막 요청부터 나중에 와야 하는 쪽의 첫 요청까지의 시간(초).
    0보다 작으면 순서가 섞인 것이다. 무작위 조건이면 빈 목록"""
    offset = CONDITIONS[name][1]
    if offset is None:
        return []
    gaps = []
    for w in range(WAVES):
        times = {role: [s for s, r in zip(start, trace) if r["wave"] == w and r["role"] == role]
                 for role in ("target", "background")}
        first, second = (("background", "target") if offset < 0 else ("target", "background"))
        gaps.append(min(times[second]) - max(times[first]))
    return gaps


def check(name, path, trace):
    """제외 사유를 돌려준다. 문제가 없으면 None"""
    d = json.loads(path.read_text())
    if d["failed"] or len(d["start_times"]) != len(trace):
        return "실패한 요청 있음"
    if d["input_lens"] != [r["input_length"] for r in trace]:
        return "입력 길이나 순서가 요청 목록과 다름"
    if set(d["output_lens"]) != {OUTPUT_LEN}:
        return f"출력이 {OUTPUT_LEN}토큰이 아닌 요청 있음"
    gaps = wave_gaps(name, trace, d["start_times"])
    if gaps and min(gaps) < MIN_GAP:
        return f"묶음의 순서나 간격이 계획과 다름 (최소 간격 {min(gaps) * 1000:.0f}ms)"
    lag = np.array(d["start_times"]) - np.array([r["timestamp"] for r in trace])
    late = np.mean(np.abs(lag - np.median(lag)) > MAX_LAG)
    if late > MAX_LATE_SHARE:
        return f"계획한 시각과 {MAX_LAG * 1000:.0f}ms 넘게 다른 요청이 {late:.0%}"
    return None


def measure(name, rep, out, monitor):
    label = f"{name}_r{rep}"
    trace = make_trace(name, rep)
    path = out / f"{label}.json"
    final = Path(f"{path}.gz")
    if is_complete(final, len(trace)):
        log(f"{label}: 이미 있음, 건너뜀")
        return
    if path.exists():
        compress(path, free_name(path, "interrupted"))
    if final.exists():
        final.rename(free_name(path, "interrupted"))

    # 워밍업은 같은 조건의 앞부분 40개를 다른 프롬프트로 보낸다
    traces = {"": trace, "warmup_": make_trace(name, 900 + rep)[:40]}
    for prefix, rows in traces.items():
        (out / "traces" / f"{prefix}{label}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows))

    for attempt in range(1, MAX_TRIES + 1):
        monitor.ensure()
        began = time.time()
        if not run_bench(out / "traces" / f"warmup_{label}.jsonl", 40,
                         out / "logs" / f"warmup_{label}.log"):
            reason = "워밍업 실패"
        else:
            began = time.time()
            ok = run_bench(out / "traces" / f"{label}.jsonl", len(trace),
                           out / "logs" / f"{label}.log", path)
            reason = check(name, path, trace) if ok and path.exists() else "벤치마크 오류"
        seconds = round(time.time() - began)
        record(out, event="run", name=label, attempt=attempt, seconds=seconds,
               requests=len(trace), excluded=reason, gpu_log_ok=monitor.is_ok())
        if path.exists():
            compress(path, final if reason is None else free_name(path, "excluded"))
        if reason is None:
            log(f"{label}: 완료 ({seconds}초)")
            return
        log(f"{label}: 제외하고 다시 측정 ({reason})")
    raise RuntimeError(f"{label}: {MAX_TRIES}번 모두 제외됨. {out}/logs를 확인하세요.")


def order(rep):
    """반복마다 시작하는 조건을 하나씩 옮기고, 짝수 번째는 거꾸로 측정한다."""
    names = list(CONDITIONS)
    k = (rep - 1) % len(names)
    names = names[k:] + names[:k]
    return names[::-1] if rep % 2 == 0 else names


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["pilot", "main"])
    mode = parser.parse_args().mode
    # 파일럿은 다른 번호를 써서 본측정과 도착 시각, 프롬프트가 겹치지 않게 한다
    reps = [90] if mode == "pilot" else [1, 2, 3, 4, 5]

    out = ROOT / "results" / "b2" / mode
    for sub in ("logs", "traces"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    check_session(out, strict=True)
    with open(out / "session.txt", "a") as f:
        f.write(f"\n===== {datetime.now()} =====\n")
        f.flush()
        subprocess.run(["nvidia-smi"], stdout=f, stderr=subprocess.STDOUT)
    monitor = GpuMonitor(out)

    began = time.time()
    servers = start_servers("single", out)
    try:
        for rep in reps:
            for name in order(rep):
                measure(name, rep, out, monitor)
    finally:
        stop_servers(servers)
    log(f"전부 끝남. 총 {(time.time() - began) / 60:.0f}분. 결과: {out}")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    main()
