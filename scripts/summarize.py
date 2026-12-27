"""결과 폴더 하나를 읽어 조건별 지표를 표로 출력하고 summary.csv로 저장한다.

사용법: python scripts/summarize.py results/pilot
계산 방법은 docs/experiment_plan.md 6번 참고
"""
import csv
import gzip
import json
import re
import sys
from pathlib import Path

import numpy as np

from run_experiment import B_BACKGROUND, B_TARGET, REQUESTS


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
    mismatched = sum(1 + len(itl) != n for itl, n in zip(d["itls"], out_len))
    for s, t, itl, n in zip(start, ttft, d["itls"], out_len):
        arrived = s + t + np.concatenate([[0.0], np.cumsum(itl)])
        times.append(arrived)
        weights.append(np.full(len(arrived), n / len(arrived)))
    return dict(start=start, end=start + latency, ttft=ttft, latency=latency,
                tpot=(latency - ttft) / (out_len - 1), tokens=out_len.sum(),
                times=np.concatenate(times), weights=np.concatenate(weights),
                order=order, concurrency=d["max_concurrency"], failed=d["failed"],
                mismatched=mismatched)


def expected(name):
    """조건 이름 -> (필요한 결과 파일과 요청 수, 사용한 GPU 수)"""
    if name.startswith("mix_"):
        return {"background": B_BACKGROUND, "target": B_TARGET}, 1
    config, level = name.split("_c")
    c = int(level)
    files = {"client1": REQUESTS[c]} if c == 1 else {
        "client1": REQUESTS[c] // 2, "client2": REQUESTS[c] // 2}
    return files, 1 if config == "single" else 2


def load_condition(folder, name):
    """조건 하나의 결과를 읽는다. 빠지거나 잘못된 파일이 있으면 ValueError"""
    files, gpus = expected(name)
    data = {}
    for tag, requests in files.items():
        path = folder / f"{name}_{tag}.json.gz"
        if not path.exists():
            raise ValueError(f"{tag} 파일 없음")
        try:
            data[tag] = load(path)
        except (OSError, EOFError, ValueError, KeyError) as e:
            raise ValueError(f"{tag} 파일을 읽을 수 없음 ({e})")
        if data[tag]["failed"]:
            raise ValueError(f"{tag}에 실패한 요청 있음")
        if len(data[tag]["start"]) != requests:
            raise ValueError(f"{tag} 요청 수가 {len(data[tag]['start'])}개 (설정 {requests}개)")
    if "target" in data:                 # 실험 B는 측정 대상만 집계
        return [data["target"]], None    # 두 부하가 GPU를 나눠 써서 GPU당 처리량은 구하지 않음
    return list(data.values()), gpus


def summarize(clients, gpus):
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
    throughput = in_window / (finish - begin)
    return {
        "요청 수": len(pool("ttft")),
        "tok/s": throughput,
        "GPU당 tok/s": throughput / gpus if gpus else "",
        "tok/s(전체 구간)": sum(c["tokens"] for c in clients) / (last - first),
        "함께 실행(%)": 100 * (finish - begin) / (last - first),
        "TTFT P50": ms(pool("ttft"), 50), "TTFT P95": ms(pool("ttft"), 95),
        "TTFT P95(처음 제외)": ms(later, 95),
        "TPOT P50": ms(pool("tpot"), 50), "TPOT P95": ms(pool("tpot"), 95),
        "E2E P50": ms(pool("latency"), 50), "E2E P95": ms(pool("latency"), 95),
        "조각 수 불일치(%)": 100 * sum(c["mismatched"] for c in clients) / len(pool("ttft")),
    }


def main():
    folder = Path(sys.argv[1])
    names = {re.sub(r"_(client\d|target|background)$", "", p.name.removesuffix(".json.gz"))
             for p in folder.glob("*.json.gz")
             if not re.search(r"_(excluded|interrupted)\d+$", p.name.removesuffix(".json.gz"))}
    rows, problems = [], []
    for name in sorted(names):
        try:
            rows.append({"조건": name, **summarize(*load_condition(folder, name))})
        except ValueError as e:
            problems.append(f"{name}: {e}")
    if problems:
        print("집계에서 뺀 조건 (파일이 빠졌거나 잘못됨)")
        print("\n".join(f"- {p}" for p in problems) + "\n")
    if not rows:
        sys.exit(f"{folder}에 집계할 수 있는 결과가 없습니다.")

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
