"""추가 실험 B2의 결과를 집계하고 조건을 비교한다.

사용법: python scripts/summarize_b2.py results/b2/main
계산 방법은 docs/experiment_b2.md 5번과 6번 참고
"""
import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np

from run_b2 import CONDITIONS, OUTPUT_LEN, WAVES, make_trace, wave_gaps

# (이름, 분자 조건, 분모 조건)
COMPARISONS = [
    ("무작위 도착: 긴 요청 / 짧은 요청", "random_long", "random_short"),
    ("1초 나중 도착: 긴 요청 / 짧은 요청", "apart_long", "apart_short"),
    ("30ms 나중 도착: 긴 요청 / 짧은 요청", "after_long", "after_short"),
    ("30ms 먼저 도착: 긴 요청 / 짧은 요청", "before_long", "before_short"),
    ("긴 요청: 30ms 먼저 / 30ms 나중", "before_long", "after_long"),
    ("긴 요청: 30ms 먼저 / 1초 나중", "before_long", "apart_long"),
    ("긴 요청: 30ms 나중 / 1초 나중", "after_long", "apart_long"),
    ("짧은 요청: 30ms 먼저 / 1초 나중", "before_short", "apart_short"),
]
COMPARED = ["TTFT P95", "TPOT P50", "E2E P95", "평균 동시 요청 수"]
T_975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}      # t 분포 97.5% 값 (자유도 1-4)


def load(name, path, trace):
    with gzip.open(path, "rt") as f:
        d = json.load(f)
    if d["failed"] or d["input_lens"] != [r["input_length"] for r in trace]:
        raise ValueError(f"{path.name}: 실패한 요청이 있거나 요청 목록과 다름")
    if set(d["output_lens"]) != {OUTPUT_LEN}:
        raise ValueError(f"{path.name}: 출력이 {OUTPUT_LEN}토큰이 아닌 요청 있음")
    start, ttft = np.array(d["start_times"]), np.array(d["ttfts"])
    latency, out_len = np.array(d["latencies"]), np.array(d["output_lens"])
    return dict(is_target=np.array([r["role"] == "target" for r in trace]),
                wave=np.array([-1 if r["wave"] is None else r["wave"] for r in trace]),
                gaps=wave_gaps(name, trace, start),
                start=start, first=start + ttft, end=start + latency, ttft=ttft, latency=latency,
                tpot=(latency - ttft) / (out_len - 1),
                # 토큰 도착 간격 가운데 100ms를 넘은 것만 요청별로 더한다
                stall=np.array([sum(gap for gap in itl if gap > 0.1) for itl in d["itls"]]))


def summarize(d):
    t, b = d["is_target"], ~d["is_target"]
    start, first = d["start"][t], d["first"][t]
    b_start, b_first = d["start"][b], d["first"][b]
    # 첫 토큰을 기다리는 구간이 함께 들어온 요청의 대기 구간과 겹친 요청
    overlap = [np.any((b_start < f) & (b_first > s)) for s, f in zip(start, first)]
    near = [np.min(np.abs(b_start - s)) <= 0.05 for s in start]
    # 도착했을 때 먼저 와서 아직 첫 토큰을 못 받은, 함께 들어온 요청 수
    ahead = [np.sum((b_start < s) & (b_first > s)) for s in start]
    # 측정 대상이 들어오기 시작해서 모두 끝날 때까지의 평균 동시 요청 수
    begin, finish = start.min(), d["end"][t].max()
    busy = np.clip(d["end"], begin, finish) - np.clip(d["start"], begin, finish)
    ms = lambda x, q: np.percentile(x[t], q) * 1000
    # 앞 묶음(함께 들어온 요청 포함)이 끝나기 전에 다음 묶음이 시작한 횟수
    late = [d["end"][d["wave"] == w].max() > d["start"][d["wave"] == w + 1].min()
            for w in range(WAVES - 1)] if d["gaps"] else []
    return {
        "측정 대상 수": int(t.sum()),
        "TTFT P50": ms(d["ttft"], 50), "TTFT P95": ms(d["ttft"], 95),
        "TPOT P50": ms(d["tpot"], 50), "TPOT P95": ms(d["tpot"], 95),
        "E2E P50": ms(d["latency"], 50), "E2E P95": ms(d["latency"], 95),
        "100ms 넘는 간격 합(중앙값)": ms(d["stall"], 50),
        "대기 구간 겹침(%)": 100 * np.mean(overlap),
        "50ms 이내 도착(%)": 100 * np.mean(near),
        "앞에서 대기하던 요청 수(평균)": np.mean(ahead),
        "평균 동시 요청 수": busy.sum() / (finish - begin),
        "묶음 최소 간격(ms)": min(d["gaps"]) * 1000 if d["gaps"] else "",
        "다음 묶음과 겹친 횟수": sum(late) if d["gaps"] else "",
    }


def ratio_ci(ratios):
    """비율의 기하평균과 95% 신뢰구간(t 분포)"""
    logs = np.log(ratios)
    mean, n = logs.mean(), len(logs)
    if n < 2:
        return np.exp(mean), None, None
    half = T_975[n - 1] * logs.std(ddof=1) / np.sqrt(n)
    return np.exp(mean), np.exp(mean - half), np.exp(mean + half)


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    folder = Path(sys.argv[1])
    reps = [90] if folder.name == "pilot" else [1, 2, 3, 4, 5]
    results, missing = {}, []
    for name in CONDITIONS:
        for rep in reps:
            path = folder / f"{name}_r{rep}.json.gz"
            try:
                results[name, rep] = summarize(load(name, path, make_trace(name, rep)))
            except (OSError, EOFError, ValueError, KeyError) as e:
                missing.append(f"- {path.name}: {e}")
    if missing:
        print("집계에서 뺀 파일 (빠졌거나 잘못됨)\n" + "\n".join(missing) + "\n")
    if not results:
        sys.exit(f"{folder}에 집계할 수 있는 결과가 없습니다.")
    write_csv(folder / "summary.csv",
              [{"조건": n, "반복": r, **v} for (n, r), v in results.items()])

    keys = list(next(iter(results.values())))
    print("조건별 중앙값 (시간은 ms)\n")
    print("| 조건 | " + " | ".join(keys) + " |")
    print("|---" * (len(keys) + 1) + "|")
    for name in CONDITIONS:
        rows = [v for (n, _), v in results.items() if n == name]
        if rows:
            print(f"| {name} | " + " | ".join(
                "-" if rows[0][k] == "" else f"{np.median([r[k] for r in rows]):.1f}"
                for k in keys) + " |")

    table = []
    for title, a, b in COMPARISONS:
        row = {"비교": title}
        for metric in COMPARED:
            ratios = [results[a, r][metric] / results[b, r][metric]
                      for r in reps if (a, r) in results and (b, r) in results]
            if not ratios:
                row[metric] = ""
                continue
            mean, low, high = ratio_ci(ratios)
            row[metric] = f"{mean:.3f}" + ("" if low is None else f" [{low:.3f}, {high:.3f}]")
        table.append(row)
    write_csv(folder / "comparison.csv", table)
    print("\n같은 반복 안의 비율: 기하평균 [95% 신뢰구간]\n")
    print("| " + " | ".join(table[0]) + " |")
    print("|---" * len(table[0]) + "|")
    for row in table:
        print("| " + " | ".join(row.values()) + " |")


if __name__ == "__main__":
    main()
