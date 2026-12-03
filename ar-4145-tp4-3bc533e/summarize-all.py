import json,statistics as st
from pathlib import Path
files = [json.loads(Path(m+"-all.json").read_text(encoding="utf-8")) for m in ["bf16","mxfp8"]]
a,b=files
assert a and len(a)==len(b)
assert all((u["position"],u["target"])==(v["position"],v["target"]) for u,v in zip(a,b))
free=json.loads(Path("bf16.json").read_text(encoding="utf-8"))["token_ids"][1]
assert free==[u["target"] for u in a]
n=len(a)
m=sum(u["top5"][0]==v["top5"][0] for u,v in zip(a,b))
hit=sum(v["target"] in v["top5"] for v in b)
bfmatch=sum(u["target"]==u["top5"][0] for u in a)
over=st.mean(len(set(u["top5"])&set(v["top5"])) for u,v in zip(a,b))
err=st.mean(abs(u["target_logprob"]-v["target_logprob"]) for u,v in zip(a,b))
t=f"""**Token-level fidelity against BF16.** We appended the full BF16 continuation to the same multimodal input and collected prompt log probabilities in both modes. Each comparison conditions on identical input images and preceding tokens. Across all **{n} generated positions**, the two modes agreed on the next-token top-1 at **{m}/{n} ({100*m/n:.1f}%)**. The BF16-generated token appeared in the MXFP8 top-5 at **{hit}/{n} ({100*hit/n:.1f}%)**. Mean top-5 overlap was **{over:.2f}/5** and the mean absolute difference in log probability of the BF16-generated token was **{err:.3f} nats**. As a check on prefill versus autoregressive decoding, BF16 prefill reproduced its own generated token at {bfmatch}/{n} positions. These measurements cover one two-image prompt."""
Path("token-summary.md").write_text(t,encoding="utf-8")
print(t)


