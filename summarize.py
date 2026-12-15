import json, statistics
from pathlib import Path
p=Path("offline-ascend-config")
def measured(f):
    return [r for l in f.read_text().splitlines() if not (r:=json.loads(l))["warmup"]]
req=measured(p/"requests.jsonl")
ranks=[measured(p/f"rank{i}.jsonl") for i in range(4)]
proof=[json.loads((p/f"offline-proof-rank{i}.json").read_text()) for i in range(4)]
assert len(req)==3 and all(len(v)==3 for v in ranks)
assert all(v["offline_expert_layers"] == v["modelslim_mxfp8_routers"] == 32 for v in proof)
assert (p/"fused.png").read_bytes()[16:24] == bytes.fromhex("0000040000000400")
data = {
 "requests": len(req),
 "e2e_median_ms": statistics.median(x["e2e_ms"] for x in req),
 "dit_per_step_mean_ms": statistics.mean(max(x["dit_ms"] for x in row)/8 for row in zip(*ranks)),
 "vae_median_ms": statistics.median(max(x["vae_ms"] for x in row) for row in zip(*ranks)),
 "peak_alloc_gib": max(x["peak_alloc_bytes"] for rank in ranks for x in rank)/2**30,
 "proof": proof,
}
p.joinpath("summary.json").write_text(json.dumps(data,indent=2)+"\n")
print(json.dumps(data))
