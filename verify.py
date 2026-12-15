"""Check the four rank records and reproduce the published table with Python 3."""
import json
import sys
from pathlib import Path
from statistics import median

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent


def read(name):
    return json.loads((root / name).read_text())


def rows(name):
    return [json.loads(line) for line in (root / name).read_text().splitlines()]


times = read("dit-combined-times.json")
assert len(times) == 4
denoise = []
samples = []
for rank in range(4):
    cfg = rows(f"cfg-{rank}.jsonl")
    assert len(cfg) == 4 and all(
        x["cfg_ready"] and not x["distilled"] and x["guidance"] == 5 for x in cfg
    )
    experts = read(f"combined-evidence-{rank}.json")
    assert len(experts) == 32 and all(
        x[1:] == ["MindIESDExpertMethod", "torch.float8_e4m3fn", "torch.float8_e4m3fn"]
        for x in experts
    )
    layout = rows(f"layout-{rank}.jsonl")
    assert all(
        (x["rank"], x["cfg"], x["sp"], x["ep"]) == (rank, rank // 2, rank % 2, 4)
        for x in layout
    )
    assert layout[0]["prefix"] > 0
    samples.append(layout[0]["sample"])
    assert any(
        x["prefix"] == 0 and x["valid"] == 2049 - rank % 2 and x["padded"] == 2049
        for x in layout
    )
    denoise.append(rows(f"combined-denoise-{rank}.jsonl"))
    assert len(denoise[-1]) == 4

assert samples[0] == samples[1] != samples[2] == samples[3]
print("First prefix sums by rank", samples)
print("Request | End-to-end ms | Denoising ms | Peak GiB")
measured = []
for i in range(1, 4):
    seconds = max(r[i]["seconds"] for r in denoise)
    gib = max(r[i]["peak_allocated_bytes"] for r in denoise) / 2**30
    measured.append((times[i] * 1000, seconds * 1000, gib))
    print(i, *(f"{v:.2f}" for v in measured[-1]), sep=" | ")
print("Median", *(f"{median(col):.2f}" for col in zip(*measured)), sep=" | ")
