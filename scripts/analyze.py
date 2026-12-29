"""본실험 A, B의 가설별 비율과, 실험 B2, C, D의 추가 분석을 계산한다.

사용법: python scripts/analyze.py
docs/results.md의 수치 중 summarize*.py가 출력하지 않는 것은 이 스크립트에서 나온다.
"""
import csv
import gzip
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

import summarize as closed
from run_b2 import make_trace
from run_cd import BUDGETS, LEVELS, REPS
from summarize_b2 import ratio_ci

RESULTS = Path(__file__).resolve().parent.parent / "results"
READING_SPEED = 5       # 읽는 속도 가정(tok/s). 근거는 docs/results.md 4번


def show(label, ratios):
    print(f"- {label}: {{:.3f}} [{{:.3f}}, {{:.3f}}]".format(*ratio_ci(np.array(ratios))))


def experiment_a():
    """블록마다 지표를 구하고, 같은 블록 안의 비율로 비교한다. 기준은 docs/experiment_plan.md 7번"""
    levels = [1, 2, 4, 8, 16, 32, 64]
    rows = {}
    for config in ("single", "tp2", "replica"):
        for c in levels:
            if config == "replica" and c == 1:
                continue
            rows[config, c] = [closed.summarize(*closed.load_condition(
                RESULTS / "main" / f"A_block{b}", f"{config}_c{c:02d}")) for b in REPS]

    def ratio(a, b, key):
        return np.array([x[key] / y[key] for x, y in zip(rows[a], rows[b])])

    print("\n## 실험 A\n\n| 구성 | C | tok/s | TPOT P50 | E2E P95 |\n|---|---|---|---|---|")
    for (config, c), values in rows.items():
        median = [np.median([v[k] for v in values]) for k in ("tok/s", "TPOT P50", "E2E P95")]
        print(f"| {config} | {c} | " + " | ".join(f"{m:.1f}" for m in median) + " |")
    print()
    single = lambda a, b: ratio(("single", a), ("single", b), "tok/s")
    show("H1-a 처리량 증가 폭 (64/32) / (2/1)", single(64, 32) / single(2, 1))
    for low, high in zip(levels, levels[1:]):
        show(f"H1-b Single {low} → {high} 처리량", single(high, low))
        show(f"H1-b Single {low} → {high} E2E P95",
             ratio(("single", high), ("single", low), "E2E P95"))
    show("H3 C=1의 TPOT, Single / TP=2", ratio(("single", 1), ("tp2", 1), "TPOT P50"))
    for c in levels[1:]:
        for key in ("tok/s", "tok/s(전체 구간)"):
            show(f"H4 C={c}의 {key}, Replica / TP=2", ratio(("replica", c), ("tp2", c), key))


def experiment_b():
    rows = {name: [closed.summarize(*closed.load_condition(RESULTS / "main" / "B", f"{name}_p{i}"))
                   for i in REPS] for name in ("mix_long", "mix_short")}
    print("\n## 실험 B (긴 요청 섞임 / 짧은 요청만)\n")
    for key in ("TTFT P95", "TPOT P50"):
        ratios = [a[key] / b[key] for a, b in zip(rows["mix_long"], rows["mix_short"])]
        show(f"{key} (쌍별 {', '.join(f'{r:.2f}' for r in ratios)})", ratios)


def target_itls(folder, name, rep):
    """도착 시각을 정한 조건에서 측정 대상인 짧은 요청의 토큰 간격(초)"""
    with gzip.open(folder / f"{name}_r{rep}.json.gz", "rt") as f:
        itls = json.load(f)["itls"]
    return [np.array(i) for i, r in zip(itls, make_trace(name, rep)) if r["role"] == "target"]


def waiting(itls, speed):
    """첫 토큰이 나온 순간부터 일정한 속도로 읽을 때, 다음 토큰을 기다린 시간의 합(초)"""
    now = waited = 0.0
    for arrived in np.cumsum(itls):
        now += 1 / speed
        if arrived > now:
            waited += arrived - now
            now = arrived
    return waited


def step_time_and_reading():
    main = RESULTS / "cd" / "main"
    folder = lambda budget, rep: main / "c" / f"r{rep}" / f"budget_{budget:04d}"
    print("\n## 실험 C: 토큰 예산이 꽉 찬 스텝의 시간 (apart_long)\n")
    steps = []
    for budget in BUDGETS:
        itls = [i for rep in REPS for i in target_itls(folder(budget, rep), "apart_long", rep)]
        # 요청마다 최대 간격의 80%를 넘는 간격을 예산이 꽉 찬 스텝으로 본다
        steps.append(1000 * np.median(np.concatenate([i[i > 0.8 * i.max()] for i in itls])))
        print(f"- {budget}: {steps[-1]:.1f}ms, 토큰 1개당 {steps[-1] / budget:.3f}ms")
    slope, fixed = np.polyfit(BUDGETS, steps, 1)
    print(f"- 직선으로 맞추면 {fixed:.1f}ms + {slope:.3f}ms × 토큰 수")

    print(f"\n## 1초에 {READING_SPEED}토큰을 읽을 때 기다린 시간\n")
    cases = [(f"B2 {name}", RESULTS / "b2" / "main", name)
             for name in ("before_long", "after_long", "apart_long", "random_long")]
    cases += [(f"C 예산 {b} {name}", b, name) for name in ("apart_long", "random_long") for b in BUDGETS]
    for label, place, name in cases:
        waits = np.array([1000 * waiting(i, READING_SPEED) for rep in REPS for i in target_itls(
            folder(place, rep) if isinstance(place, int) else place, name, rep)])
        print(f"- {label}: 중앙값 {np.median(waits):.0f}ms, 기다린 요청 {100 * np.mean(waits > 1):.1f}%")


def clock_during_d():
    """실험 D를 측정하는 동안 GPU 0의 평균 클럭과, 처리량 비율을 클럭 비율로 나눈 값"""
    main = RESULTS / "cd" / "main"
    with open(main / "gpu.csv") as f:
        log = [(datetime.strptime(r["timestamp"][:19], "%Y/%m/%d %H:%M:%S"),
                float(r["clocks.sm"].split()[0]), float(r["temperature.gpu"]))
               for r in csv.DictReader(f, skipinitialspace=True) if r["index"].strip() == "0"]
    clock, speed = {}, {}
    print("\n## 실험 D: 측정하는 동안의 GPU 0 클럭\n")
    for c in LEVELS:
        clock[c], speed[c], heat = [], [], []
        for rep in REPS:
            paths = [main / "d" / f"r{rep}" / f"single_c{c:03d}_client{i}.json.gz" for i in (1, 2)]
            runs = []
            for path in paths:
                with gzip.open(path, "rt") as f:
                    d = json.load(f)
                end = datetime.strptime(d["date"], "%Y%m%d-%H%M%S")
                runs.append((end - timedelta(seconds=d["duration"]), end))
            begin, finish = max(r[0] for r in runs), min(r[1] for r in runs)
            inside = [(mhz, t) for when, mhz, t in log if begin <= when <= finish]
            clock[c].append(np.mean([i[0] for i in inside]))
            heat.append(np.mean([i[1] for i in inside]))
            speed[c].append(closed.summarize([closed.load(p) for p in paths], 1)["tok/s"])
        print(f"- C={c}: {np.mean(clock[c]):.0f}MHz, {np.mean(heat):.1f}도")
    for low, high in ((64, 96), (64, 128), (128, 160)):
        tok = np.array(speed[high]) / speed[low]
        mhz = np.array(clock[high]) / clock[low]
        show(f"{low} → {high} 처리량 (회차별 {', '.join(f'{x:.3f}' for x in tok)})", tok)
        show(f"{low} → {high} 클럭 (회차별 {', '.join(f'{x:.3f}' for x in mhz)})", mhz)
        show(f"{low} → {high} 처리량 비율 / 클럭 비율", tok / mhz)


if __name__ == "__main__":
    experiment_a()
    experiment_b()
    step_time_and_reading()
    clock_during_d()
