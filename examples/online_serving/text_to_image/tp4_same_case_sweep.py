# SPDX-License-Identifier: Apache-2.0
"""Sequential TP4 benchmark. One HTTP response carries only the first latent."""

import csv
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import requests


def summarize_batch(bs, samples, repeat, sla, outcome):
    """Count only completed requests. One SLA miss disqualifies the entire batch size."""
    times = [t for t, _ in samples]
    stages = [t for _, t in samples if t is not None and t > 0]
    n = len(times)
    passed = sum(t <= sla for t in times)
    row = dict(
        batch=bs, completed=n, within_sla=passed, status=outcome, eligible=outcome == "ok" and passed == n == repeat
    )
    for name, values in (("e2e", times), ("vit_dit", stages)):
        # Nearest-rank P95. Incomplete stage metrics must not change the denominator.
        valid = n > 0 and len(values) == n
        row[f"{name}_mean_s"] = sum(values) / n if valid else None
        row[f"{name}_p95_s"] = sorted(values)[math.ceil(0.95 * n) - 1] if valid else None
        row[f"{name}_max_s"] = max(values) if valid else None
        row[f"{name}_images_s"] = bs * n / sum(values) if valid else None
    row["other_mean_s"] = (sum(times) - sum(stages)) / n if n and len(stages) == n else None
    return row


def report(out, batches, **summary):
    passing = [row for row in batches if row["eligible"]]
    best = max(passing, key=lambda row: row["e2e_images_s"], default=None)
    summary.update(max_passing_batch=max((row["batch"] for row in passing), default=0), best_tp4=best)
    if batches:
        with (out / "batches.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(batches[0]))
            writer.writeheader()
            writer.writerows(batches)
    if best:
        rate = best["e2e_images_s"]
        dual = 2 * rate
        summary.update(
            estimated_dual_tp4_images_s=dual, sp8ep8_target_images_s={"1.3x": 1.3 * dual, "1.5x": 1.5 * dual}
        )
        print(
            f"Best passing TP4 BS={best['batch']} E2E={rate:.4f} simulated images/s "
            f"max={best['e2e_max_s']:.4f}s | estimated dual TP4={dual:.4f} | "
            f"SP8EP8 target={1.3 * dual:.4f}..{1.5 * dual:.4f} simulated images/s"
        )
    else:
        print("No complete batch size passed the SLA. No TP4 baseline.")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main(pid):
    rows = Path(os.environ["HY3_SAME_CASE_ROWS_FILE"])
    out = rows.parent
    log = out / "server.log"
    case = int(os.getenv("CASE_ID", "8"))
    sla = float(os.getenv("SLA_S", "10"))
    limit = int(os.getenv("MAX_BATCH", "16"))
    warmup = int(os.getenv("WARMUP", "2"))
    repeat = int(os.getenv("REPEAT", "10"))
    cases = json.loads(Path(os.environ["CASES_FILE"]).read_text())["cases"]
    if not (
        1 <= case <= len(cases) and 1 <= limit <= 16 and sla > 0 and warmup >= 0 and repeat >= 1 and math.isfinite(sla)
    ):
        raise ValueError("Invalid CASE_ID, MAX_BATCH (1..16), SLA_S WARMUP or REPEAT")
    selected = cases[case - 1]
    body = dict(selected["request"], model="hyimage3", stream=False)
    extra = body.setdefault("extra_body", {})
    extra["return_stage_metrics"] = True
    refs = selected.get("references", "N/A")
    size = extra.get("size", "N/A")
    url = "http://127.0.0.1:" + os.environ["PORT"]
    session = requests.Session()
    session.trust_env = False
    print(f"Waiting for TP4 on {url}, devices={os.environ['DEVICES']} case={case} SLA={sla}s")
    fingerprint = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    print(f"Single replicated case, {warmup} BS1 warmups, {repeat} trials per BS, all must meet SLA")
    batches = []
    samples = []
    iteration = 0
    stop = "batch_limit"
    failure = ""
    phase, bs, elapsed, offset = "startup", 0, None, 0
    with (out / "samples.csv").open("w", buffering=1, newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "phase",
                "case",
                "batch",
                "e2e_s",
                "simulated_images_s",
                "status",
                "request_id",
                "references",
                "size",
                "vit_dit_stage_s",
                "iteration",
                "vit_dit_images_s",
                "other_s",
            ]
        )
        try:
            deadline = time.monotonic() + 1800
            while True:
                os.kill(pid, 0)
                try:
                    if session.get(url + "/health", timeout=3).status_code == 200:
                        break
                except requests.RequestException:
                    pass
                if time.monotonic() > deadline:
                    raise TimeoutError("Server readiness timed out")
                time.sleep(2)
            print("Server ready")
            for index in range(1 - warmup, limit * repeat + 1):
                phase = "warmup" if index <= 0 else "measure"
                if index <= 0:
                    bs, iteration = 1, index + warmup
                else:
                    bs = (index - 1) // repeat + 1
                    iteration = (index - 1) % repeat + 1
                    if iteration == 1:
                        samples = []
                elapsed = None
                offset = log.stat().st_size
                tmp = rows.with_suffix(".tmp")
                tmp.write_text(str(bs))
                tmp.replace(rows)
                start = time.perf_counter()
                response = session.post(url + "/v1/chat/completions", json=body, timeout=(5, 180))
                elapsed = time.perf_counter() - start
                if not response.ok:
                    raise RuntimeError(f"HTTP {response.status_code}: {response.text[:400]}")
                result = response.json()
                if not result.get("image", "").startswith("data:application/x-torch-tensor;base64,"):
                    raise RuntimeError("Expected a serialized DiT latent")
                if bs > 1:
                    with log.open("rb") as server:
                        server.seek(offset)
                        if f"TP4 same-case batch={bs} latent_shape=({bs},".encode() not in server.read():
                            raise RuntimeError("Missing matching DiT batch shape in server.log")
                status = "sla_exceeded" if phase == "measure" and elapsed > sla else "ok"
                # Match test.py: stage 0 is combined ViT + DiT, never substitute HTTP time.
                durations = (result.get("metrics") or {}).get("stage_durations") or {}
                milliseconds = durations.get("stage_0_gen_ms")
                stage = milliseconds / 1000 if milliseconds is not None and milliseconds > 0 else None
                stage_text = f"{stage:.4f}s" if stage is not None else "N/A"
                stage_rate = f"{bs / stage:.4f}" if stage else "N/A"
                other = f"{elapsed - stage:.6f}" if stage else ""
                writer.writerow(
                    [
                        phase,
                        case,
                        bs,
                        f"{elapsed:.6f}",
                        f"{bs / elapsed:.4f}",
                        status,
                        result.get("id"),
                        refs,
                        size,
                        f"{stage:.6f}" if stage is not None else "",
                        iteration,
                        stage_rate if stage else "",
                        other,
                    ]
                )
                print(
                    f"{phase} case{case:02d} refs={refs} size={size} BS={bs} iter={iteration} "
                    f"client(E2E)={elapsed:.4f}s vit+dit_stage={stage_text} "
                    f"simulated_images/s={bs / elapsed:.4f} vit+dit_images/s={stage_rate} {status}"
                )
                if phase == "measure":
                    samples.append((elapsed, stage))
                    if iteration == repeat or status != "ok":
                        row = summarize_batch(bs, samples, repeat, sla, status)
                        batches.append(row)
                        print(
                            f"BS={bs} passed={row['within_sla']}/{repeat} "
                            f"E2E mean={row['e2e_mean_s']:.4f}s p95={row['e2e_p95_s']:.4f}s "
                            f"max={row['e2e_max_s']:.4f}s simulated_images/s={row['e2e_images_s']:.4f} "
                            f"eligible={row['eligible']}"
                        )
                if status != "ok":
                    stop = status
                    break
        except Exception as exc:
            time.sleep(2)
            failure = str(exc)
            with log.open("rb") as server:
                server.seek(offset)
                details = server.read().decode(errors="replace") + failure
            oom = re.search(
                r"out of memory|OutOfMemoryError|ACL_ERROR_RT_MEMORY_ALLOCATION|EZ9999.*alloc device memory failed",
                details,
                re.I,
            )
            stop = "oom" if oom and phase == "measure" else "error"
            writer.writerow([phase, case, bs, elapsed, "", stop, "", refs, size, "", iteration, "", ""])
            if phase == "measure":
                batches.append(summarize_batch(bs, samples, repeat, sla, stop))
            print(f"{phase} BS={bs} {stop}: {failure}")
    report(
        out,
        batches,
        case=case,
        references=refs,
        size=size,
        steps=extra.get("num_inference_steps"),
        seed=extra.get("seed"),
        request_sha256=fingerprint,
        devices=os.environ["DEVICES"],
        scenario="single request replicated, first latent returned",
        sla_s=sla,
        repeat=repeat,
        warmup=warmup,
        stop=stop,
        last_batch=bs,
        error=failure,
    )
    return int(stop == "error")


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1])))
