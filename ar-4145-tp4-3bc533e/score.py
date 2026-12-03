import json,os,sys,statistics as st,math
from pathlib import Path
import numpy as np
from FlagEmbedding import BGEM3FlagModel
case=json.loads(Path("case.json").read_text())
a,b=[json.loads(Path(n+".json").read_text()) for n in ("bf16","mxfp8")]
texts=[v["texts"][1].lstrip("\n") for v in (a,b)]
model=BGEM3FlagModel(str(Path("bge-m3").resolve()),devices="cpu",use_fp16=False)
emb=[model.encode([s],return_dense=True,return_sparse=False,return_colbert_vecs=False)["dense_vecs"][0] for s in texts]
def cos(x,y):
 return float(np.dot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y)))
def prefix(x,y):
 return next((i for i,(j,k) in enumerate(zip(x,y)) if j!=k),min(len(x),len(y)))
out={"revision":a["revision"],"case_revision":a["case_revision"],"modes":{}}
for j,(key,v) in enumerate([("bf16",a),("mxfp8",b)]):
 t=v["times"][1:];counts=[len(ids) for ids in v["token_ids"]]
 out["modes"][key]={"input_tokens":v["input_tokens"],"output_tokens":counts,"first_s":v["times"][0],"warm_s":t,"median_s":st.median(t),"warm_output_tok_s":sum(counts[1:])/sum(t),"identical_repeats":all(ids==v["token_ids"][1] for ids in v["token_ids"][2:])}
align=[]
for u,v in zip(a["aligned"],b["aligned"],strict=True):
 assert u["position"]==v["position"] and u["ref"]==v["ref"]
 tid=str(u["ref"]);bs=sorted(u["logprobs"],key=u["logprobs"].get,reverse=True);ms=sorted(v["logprobs"],key=v["logprobs"].get,reverse=True)
 align.append({"pos":u["position"],"same":u["top1"]==v["top1"],"in_top5":tid in ms[:5],"overlap":len(set(bs[:5])&set(ms[:5])),"abs_lnprob_diff":abs(u["logprobs"][tid]-v["logprobs"][tid]) if tid in u["logprobs"] and tid in v["logprobs"] else None})
out.update({"free_generation_token_prefix":prefix(a["token_ids"][1],b["token_ids"][1]),"pair_semantic_similarity":cos(emb[0],emb[1]),"aligned":align})
Path("results.json").write_text(json.dumps(out,ensure_ascii=False,indent=2))
print(json.dumps({**out,"aligned":{"n":len(align),"top1":sum(i["same"] for i in align),"in_top5":sum(i["in_top5"] for i in align)}}))
