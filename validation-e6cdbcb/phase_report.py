from pathlib import Path
import json,re,statistics as st
summary={"revision":"e6cdbcbf05e1bf46b50f8ccc40aa6cd908526478","model":"HunyuanImage-3.0-Instruct-Distil","prompt":json.loads(Path("case.json").read_text())["PROMPT"],"parallelism":"TP4 / EP off","input_tokens":11006,"decode_tokens":128,"modes":{}}
for m in ("bf16","mxfp8"):
    rows=json.loads(Path(m+"-phases.json").read_text())
    pairs=[{r["tokens"]:r["seconds"] for r in rows if r["group"]==i} for i in range(7)]
    pre=[1000*r[1] for r in pairs];dec=[1000*(r[129]-r[1])/128 for r in pairs]
    logs=Path(m+"-phases.log").read_text(errors="replace")
    load={int(a):float(b) for a,b in re.findall(r"Worker_TP(\d+).*?Model loading took ([\d.]+) GiB",logs)}
    ranks=[json.loads(Path(f"{m}-probe.{i}.json").read_text()) for i in range(4)]
    phases=[]
    for i in range(4):
        series=[json.loads(l) for l in Path(f"{m}-probe.{i}.jsonl").read_text().splitlines()]
        series=[step for step in series if step[0]!=0]
        assert [x[0] for x in series]==[11006]+[1]*128
        phases.append({"rank":i,"prefill_ms":1000*series[0][1],"median_decode_ms":1000*st.median(d for _,d in series[1:]),"step_ms":[d*1000 for _,d in series]})
    assert len(load)==4
    summary["modes"][m]={"warm_pair_seconds":[[r[1],r[129]] for r in pairs],"prefill_ms":st.median(pre),"prefill_range_ms":[min(pre),max(pre)],"prefill_input_tps":11006000/st.median(pre),"decode_ms_per_token":st.median(dec),"decode_range_ms":[min(dec),max(dec)],"decode_output_tps":1000/st.median(dec),"fixed129_s":st.median(r[129] for r in pairs),"model_load_gib":load,"memory_per_rank":ranks,"worker_profile":phases}
Path("ar-phase-results.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2))
for m,r in summary["modes"].items():print(m,{k:v for k,v in r.items() if k not in ("worker_profile","memory_per_rank","warm_pair_seconds")},r["memory_per_rank"][0],r["worker_profile"][0]["prefill_ms"])
