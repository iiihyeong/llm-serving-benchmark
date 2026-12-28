"""추가 실험 C, D의 결과를 집계하고 조건을 비교한다.

사용법: python scripts/summarize_cd.py results/cd/main
계산 방법은 docs/experiment_cd.md 참고
"""
import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np

import summarize as closed
import summarize_b2 as timed
from run_b2 import make_trace
from run_cd import (BUDGETS, LEVELS, MAX_RECORD_GAP, PILOT_BUDGETS, PILOT_LEVELS, PILOT_REP, REPS,
                    TRACE_CONDITIONS)

BASE_BUDGET = 2048
MIN_DURING = 95       # apart_long에서 긴 요청이 생성 도중에 들어온 비율의 최솟값(%). 문서 1번의 기준
LONG_GAP = 0.04       # 생성만 하는 스텝(약 15ms)보다 뚜렷하게 긴 토큰 간격의 기준(초)

# 실험 C에서 2,048과 비교할 (조건, 지표)
C_COMPARED = [
    ("apart_long", "최대 간격(중앙값)"), ("apart_long", "ITL P99"), ("apart_long", "TPOT P50"),
    ("apart_long", "E2E P95"), ("before_long", "TTFT P95"), ("before_long", "E2E P95"),
    ("random_long", "TTFT P95"), ("random_long", "ITL P99"), ("random_long", "최대 간격(중앙값)"),
    ("random_long", "E2E P95"), ("throughput", "tok/s"), ("throughput", "TTFT P95"),
]
# 실험 D에서 비교할 (분자 C, 분모 C). 앞의 두 개가 포화 기준을 적용하는 구간이다.
D_COMPARED = [(128, 64), (256, 128), (96, 64), (160, 128), (192, 160), (256, 192)]


def read_itls(path):
    with gzip.open(path, "rt") as f:
        return [np.array(itl) for itl in json.load(f)["itls"]]


def itl_stats(itls):
    ms = 1000
    return {"ITL P99": np.percentile(np.concatenate(itls), 99) * ms,
            "최대 간격(중앙값)": np.median([i.max() for i in itls]) * ms,
            f"{LONG_GAP * ms:.0f}ms 넘는 간격 수(중앙값)": np.median([(i > LONG_GAP).sum() for i in itls])}


def pick(row, keys):
    return {k: row[k] for k in keys}


def arrived_during(data):
    """같은 묶음의 긴 요청이 모두, 첫 토큰을 받은 뒤부터 응답이 끝나기 전 사이에 들어온 요청의 비율(%)"""
    t = data["is_target"]
    inside = []
    for wave, first, end in zip(data["wave"][t], data["first"][t], data["end"][t]):
        arrivals = data["start"][~t & (data["wave"] == wave)]
        inside.append(first <= arrivals.min() and arrivals.max() < end)
    return 100 * float(np.mean(inside))


def summarize_timed(folder, name, rep):
    path = folder / f"{name}_r{rep}.json.gz"
    data = timed.load(name, path, make_trace(name, rep))
    itls = [i for i, target in zip(read_itls(path), data["is_target"]) if target]
    row = timed.summarize(data)
    return {**pick(row, ["TTFT P50", "TTFT P95", "TPOT P50", "E2E P95"]), **itl_stats(itls),
            **pick(row, ["평균 동시 요청 수", "묶음 최소 간격(ms)", "다음 묶음과 겹친 횟수"]),
            "생성 도중 도착(%)": arrived_during(data) if name == "apart_long" else ""}


def load_closed(folder, name, requests):
    paths = [folder / f"{name}_client{i}.json.gz" for i in (1, 2)]
    clients = [closed.load(p) for p in paths]
    if any(c["failed"] or len(c["start"]) != requests // 2 for c in clients):
        raise ValueError("실패한 요청이 있거나 요청 수가 다름")
    row = pick(closed.summarize(clients, 1), [
        "tok/s", "tok/s(전체 구간)", "TTFT P50", "TTFT P95", "TTFT P95(처음 제외)", "TPOT P50", "E2E P95"])
    return clients, {**row, **itl_stats([i for p in paths for i in read_itls(p)])}


def server_state(rows, clients):
    """두 벤치마크가 함께 실행된 구간의 서버 상태와, 측정하는 동안 늘어난 preemption 횟수.
    서버 기록이 없으면 빈칸으로 둔다."""
    names = ["처리 중(중앙값)", "처리 중(최대)", "대기(중앙값)", "대기(최대)",
             "KV 사용률(중앙값, %)", "KV 사용률(최대, %)", "preemption", "서버 기록 최대 간격(초)"]
    if not rows.size:
        return dict.fromkeys(names, "")
    first = min(c["start"].min() for c in clients)
    last = max(c["end"].max() for c in clients)
    begin = max(c["start"].min() for c in clients)
    finish = min(c["end"].max() for c in clients)
    t = rows[:, 0]
    window = rows[(t >= begin) & (t <= finish)]
    before, during = rows[t < first], rows[(t >= first) & (t <= last + 2)]
    if not len(window) or not len(before):
        return dict.fromkeys(names, "")
    return dict(zip(names, [
        np.median(window[:, 1]), window[:, 1].max(), np.median(window[:, 2]), window[:, 2].max(),
        100 * np.median(window[:, 3]), 100 * window[:, 3].max(), during[-1, 4] - before[-1, 4],
        np.diff(np.concatenate([[begin], window[:, 0], [finish]])).max()]))


def expected(top, experiment):
    """있어야 하는 모든 (조건, 회차)"""
    pilot = top.name == "pilot"
    reps = [PILOT_REP] if pilot else REPS
    if experiment == "c":
        return [(b, n, r) for r in reps for b in (PILOT_BUDGETS if pilot else BUDGETS)
                for n in TRACE_CONDITIONS + ["throughput"]]
    return [(c, r) for r in reps for c in (PILOT_LEVELS if pilot else LEVELS)]


def read_metrics(path):
    if not path.exists():
        return np.empty((0, 5))
    return np.array([[float(v) for v in line.split(",")] for line in path.read_text().splitlines()[1:]])


def collect(top, experiment):
    """{(조건, 회차): 지표}, 빠졌거나 읽지 못한 조건, 확인이 필요한 점"""
    results, missing, notes, metrics = {}, [], [], {}
    for key in expected(top, experiment):
        rep, label = key[-1], " ".join(map(str, key[:-1]))
        folder = top / experiment / f"r{rep}"
        if rep not in metrics:
            metrics[rep] = read_metrics(folder / "server_metrics.csv")
        try:
            if experiment == "d":
                clients, row = load_closed(folder, f"single_c{key[0]:03d}", 10 * key[0])
                row.update(server_state(metrics[rep], clients))
            elif key[1] == "throughput":
                clients, row = load_closed(folder / f"budget_{key[0]:04d}", f"throughput_r{rep}", 640)
                row.update(server_state(metrics[rep], clients))
            else:
                row = summarize_timed(folder / f"budget_{key[0]:04d}", key[1], rep)
        except FileNotFoundError:
            missing.append(f"{label}, {rep}회차: 파일 없음")
            continue
        except (OSError, EOFError, ValueError, KeyError) as e:
            missing.append(f"{label}, {rep}회차: {e}")
            continue
        results[key] = row
        gap = row.get("서버 기록 최대 간격(초)", 0)
        if gap == "" or gap > MAX_RECORD_GAP:
            notes.append(f"{label}, {rep}회차: 서버 상태 기록이 " + ("없음" if gap == "" else f"{gap:.0f}초 끊김"))
        if row.get("생성 도중 도착(%)", "") != "" and row["생성 도중 도착(%)"] < 100:
            notes.append(f"{label}, {rep}회차: 긴 요청이 생성 도중에 들어온 비율이 {row['생성 도중 도착(%)']:.0f}%"
                         + (" (해석 기준을 적용하지 않음)" if row["생성 도중 도착(%)"] < MIN_DURING else ""))
        if row.get("다음 묶음과 겹친 횟수") not in (None, "", 0):
            notes.append(f"{label}, {rep}회차: 다음 묶음과 {row['다음 묶음과 겹친 횟수']}번 겹침")
    return results, missing, notes


def show(rows):
    print("| " + " | ".join(rows[0]) + " |")
    print("|---" * len(rows[0]) + "|")
    for row in rows:
        print("| " + " | ".join(f"{v:.1f}" if isinstance(v, float) else str(v)
                                for v in row.values()) + " |")


def medians(results, key):
    rows = [v for k, v in results.items() if k[:-1] == key]
    return {k: "-" if rows[0][k] == "" else float(np.median([r[k] for r in rows])) for k in rows[0]}


def ratio(results, a, b, metric):
    reps = sorted({k[-1] for k in results})
    values = [results[(*a, r)][metric] / results[(*b, r)][metric]
              for r in reps if (*a, r) in results and (*b, r) in results]
    if not values:
        return "n=0"
    mean, low, high = timed.ratio_ci(values)
    return f"{mean:.3f}" + ("" if low is None else f" [{low:.3f}, {high:.3f}]") + f", n={len(values)}"


def kv_sizes(top):
    """토큰 예산마다 서버 로그에서 읽은 KV cache 용량"""
    sizes = {}
    for path in top.glob("c/r*/budget_*/runs.jsonl"):
        for line in path.read_text().splitlines():
            event = json.loads(line)
            if event["event"] == "server":
                sizes.setdefault(int(path.parent.name[7:]), set()).add(event["kv_cache_tokens"])
    return sizes


def report_c(top, results):
    print("\n# 실험 C: 토큰 예산 (조건별 중앙값, 시간은 ms)")
    for name in TRACE_CONDITIONS + ["throughput"]:
        rows = [{"토큰 예산": b, **medians(results, (b, name))} for b in BUDGETS
                if any(k[:2] == (b, name) for k in results)]
        if rows:
            print(f"\n## {name}\n")
            show(rows)
    print("\nKV cache 용량(토큰): " + ", ".join(
        f"{b}: {'/'.join(map(str, sorted(s, key=str)))}" for b, s in sorted(kv_sizes(top).items())))
    values = [{"토큰 예산": b, "조건": name, "회차": rep, "지표": k, "값": v}
              for (b, name, rep), row in results.items() for k, v in row.items()]
    table = [{"조건": n, "지표": m, **{f"{b} / {BASE_BUDGET}": ratio(results, (b, n), (BASE_BUDGET, n), m)
                                   for b in BUDGETS if b != BASE_BUDGET}} for n, m in C_COMPARED]
    return values, table


def report_d(top, results):
    print("\n# 실험 D: 동시 요청 수 (조건별 중앙값, 시간은 ms)\n")
    show([{"C": c, **medians(results, (c,))} for c in LEVELS if any(k[0] == c for k in results)])
    values = [{"C": c, "회차": rep, "지표": k, "값": v}
              for (c, rep), row in results.items() for k, v in row.items()]
    table = [{"C": f"{b} → {a}", **{m: ratio(results, (a,), (b,), m)
                                   for m in ("tok/s", "tok/s(전체 구간)", "TTFT P95", "TPOT P50", "E2E P95")}}
             for a, b in D_COMPARED]
    return values, table


def main():
    top = Path(sys.argv[1])
    for experiment, report in [("c", report_c), ("d", report_d)]:
        results, missing, notes = collect(top, experiment)
        total = len(expected(top, experiment))
        state = "모두 있음" if not missing else "미완료. 아래 비율을 결론에 쓰지 않는다"
        print(f"\n[실험 {experiment.upper()}] 있어야 하는 결과 {total}개 중 {len(results)}개 ({state})")
        for title, lines in [("빠졌거나 잘못된 결과", missing), ("확인이 필요한 점", notes)]:
            if lines:
                print(f"{title}:\n" + "\n".join(f"- {line}" for line in lines))
        if not results:
            continue
        values, table = report(top, results)
        timed.write_csv(top / f"summary_{experiment}.csv", values)
        if top.name == "pilot":            # 파일럿은 한 번만 재므로 비교하지 않는다
            continue
        print("\n같은 회차 안의 비율: 기하평균 [95% 신뢰구간], n은 비교에 들어간 회차 수\n")
        show(table)
        timed.write_csv(top / f"comparison_{experiment}.csv", table)


if __name__ == "__main__":
    main()
