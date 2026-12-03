from pathlib import Path
import statistics as st,json,math
a,b=[json.loads(Path(m+".json").read_text()) for m in ("arbf","armx")]
summary={"commit":"3bc533e127452bb697d7672e408e73d947b5c335","performance":{},"quality":{}}
for k,v in a["perf"].items():
    row={}
    for label,d in [("bf16",a),("mxfp8",b)]:
        m=d["perf"][k]
        assert m["input_tokens"]==v["input_tokens"]
        t=m["warm"]
        row[label]={"input_tokens":m["input_tokens"],"median":st.median(t),"min":min(t),"max":max(t),"aggregate_output_tok_s":len(t)*m["output_tokens"]/sum(t)}
    summary["performance"][k]=row
for k in a["generation"]:
    x,y=[v["generation"][k] for v in (a,b)]
    assert x["input_len"]==y["input_len"]
    pfx=next((i for i,(v,w) in enumerate(zip(x["tokens"],y["tokens"])) if v!=w),min(len(x["tokens"]),len(y["tokens"])))
    aligned=list(zip(a["aligned"][k],b["aligned"][k],strict=True))
    rows=[]
    for u,v in aligned:
        assert u["ref"]==v["ref"]
        tok=str(u["ref"])
        ub=sorted(u["lp"],key=u["lp"].get,reverse=True)
        vb=sorted(v["lp"],key=v["lp"].get,reverse=True)
        rows.append({"top1":u["top1"]==v["top1"],"ref_in_top5":tok in vb[:5],"abs_delta_ln_p":abs(u["lp"][tok]-v["lp"][tok]) if tok in u["lp"] and tok in v["lp"] else None,"top5_overlap":len(set(ub[:5])&set(vb[:5]))})
    summary["quality"][k]={"matched_free_prefix":pfx,"n_bf":len(x["tokens"]),"n_mx":len(y["tokens"]),"aligned":rows,"bf_text":x["text"],"mx_text":y["text"]}
Path("summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2))
for k,v in summary["performance"].items():print(k,v)
for k,v in summary["quality"].items():
 print(k,v["matched_free_prefix"],sum(r["top1"] for r in v["aligned"]),v["bf_text"][:135],v["mx_text"][:135])
rows=[r for v in summary["quality"].values() for r in v["aligned"]]
d=[r["abs_delta_ln_p"] for r in rows if r["abs_delta_ln_p"] is not None]
print("TOTAL",len(rows),sum(r["top1"] for r in rows),sum(r["ref_in_top5"] for r in rows),len(d),st.mean(d),st.mean(r["top5_overlap"] for r in rows))
