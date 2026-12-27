"""결과 폴더 하나를 읽어 조건별 지표를 표로 출력하고 summary.csv로 저장한다.

사용법: python scripts/summarize.py results/pilot
계산 방법은 docs/experiment_plan.md 6번 참고
"""
import csv
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def load(path):
    with gzip.open(path, "rt") as f:
        d = json.load(f)
    start = np.array(d["start_times"])
    ttft = np.array(d["ttfts"])
    latency = np.array(d["latencies"])
    out_len = np.array(d["output_lens"])
    order = np.argsort(start)
    # 토큰이 도착한 시각. 한 조각에 토큰이 여러 개 담기면 개수를 나눠 갖는다.
    times, weights = [], []
    for s, t, itl, n in zip(start, ttft, d["itls"], out_len):
        arrived = s + t + np.concatenate([[0.0], np.cumsum(itl)])
        times.append(arrived)
        weights.append(np.full(len(arrived), n / len(arrived)))
    return dict(start=start, end=start + latency, ttft=ttft, latency=latency,
                tpot=(latency - ttft) / (out_len - 1), tokens=out_len.sum(),
                times=np.concatenate(times), weights=np.concatenate(weights),
                order=order, concurrency=d["max_concurrency"], failed=d["failed"])


def summarize(clients):
    first = min(c["start"].min() for c in clients)
    last = max(c["end"].max() for c in clients)
    begin = max(c["start"].min() for c in clients)     # 모두 시작한 시각
    finish = min(c["end"].max() for c in clients)      # 하나라도 끝난 시각
    in_window = sum(c["weights"][(c["times"] >= begin) & (c["times"] <= finish)].sum()
                    for c in clients)
    pool = lambda key: np.concatenate([c[key] for c in clients])
    # 벤치마크마다 처음 들어간 요청(동시 요청 수만큼)을 뺀 TTFT
    later = np.concatenate([c["ttft"][c["order"][int(c["concurrency"]):]] for c in clients])
    ms = lambda values, q: np.percentile(values, q) * 1000
    return {
        "요청 수": len(pool("ttft")),
        "tok/s": in_window / (finish - begin),
        "tok/s(전체 구간)": sum(c["tokens"] for c in clients) / (last - first),
        "함께 실행(%)": 100 * (finish - begin) / (last - first),
        "TTFT P50": ms(pool("ttft"), 50), "TTFT P95": ms(pool("ttft"), 95),
        "TTFT P95(처음 제외)": ms(later, 95),
        "TPOT P50": ms(pool("tpot"), 50), "TPOT P95": ms(pool("tpot"), 95),
        "E2E P50": ms(pool("latency"), 50), "E2E P95": ms(pool("latency"), 95),
        "실패": sum(c["failed"] for c in clients),
    }


def main():
    folder = Path(sys.argv[1])
    groups = defaultdict(list)
    for path in sorted(folder.glob("*.json.gz")):
        name, tag = path.name.removesuffix(".json.gz").rsplit("_", 1)
        if tag.startswith("client") or tag == "target":   # 실험 B는 측정 대상만 집계
            groups[name].append(load(path))
    if not groups:
        sys.exit(f"{folder}에 결과 파일이 없습니다.")

    rows = [{"조건": name, **summarize(clients)} for name, clients in groups.items()]
    with open(folder / "summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print("| " + " | ".join(rows[0]) + " |")
    print("|" + "---|" * len(rows[0]))
    for row in rows:
        print("| " + " | ".join(f"{v:.1f}" if isinstance(v, float) else str(v)
                                for v in row.values()) + " |")


if __name__ == "__main__":
    main()
