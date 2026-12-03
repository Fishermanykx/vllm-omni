import copy,json,os,sys,time
from pathlib import Path
from transformers import AutoTokenizer
from vllm_omni import Omni
from vllm_omni.model_extras.hunyuan_image3 import build_ar_stage_inputs,validate_ar_tokenizer

def main():
 mode=sys.argv[1]; model=os.environ["HY_MODEL"]
 tokenizer=AutoTokenizer.from_pretrained(model,trust_remote_code=True)
 validate_ar_tokenizer(tokenizer)
 prompts=[("math","What is two plus two?"),("portrait",Path("prompt.txt").read_text().strip()),("apple","A red apple on a wooden table beside a blue ceramic mug."),("street","An empty cobblestone street at dusk, wet pavement reflecting a yellow streetlamp.")]
 inputs={}
 for k,s in prompts:
    kw={} if k=="math" else {"bot_task":"recaption","use_system_prompt":"en_unified"}
    v=build_ar_stage_inputs(s,tokenizer,kw,text_output=k=="math",height=1024,width=1024)
    inputs[k]=(dict(prompt_token_ids=list(v.prompt_token_ids),modalities=["text"]),v.stop_token_ids)
 engine=Omni(model=model,deploy_config=mode+".yaml",trust_remote_code=True,enforce_eager=True,log_stats=True)
 default=engine.default_sampling_params_list[0]
 result={"perf":{},"generation":{},"aligned":{}}
 def save():
    Path(mode+".json").write_text(json.dumps(result,indent=2))
 def run(key,n,*,fixed=False,add=(),probs=None):
    prompt,stops=inputs[key]; prompt=copy.deepcopy(prompt); prompt["prompt_token_ids"].extend(add)
    p=copy.deepcopy(default); p.max_tokens=n;p.min_tokens=n if fixed else 0;p.ignore_eos=fixed;p.stop_token_ids=[] if fixed else stops;p.temperature=0.;p.top_p=1.;p.seed=42;p.logprobs=probs
    t=time.perf_counter()
    outs=list(engine.generate([prompt],sampling_params_list=[p]))
    dt=time.perf_counter()-t
    req=getattr(outs[-1],"request_output",outs[-1]); out=req.outputs[0]
    if req.prompt_token_ids is not None:
        assert list(req.prompt_token_ids)==prompt["prompt_token_ids"], (len(req.prompt_token_ids),len(prompt["prompt_token_ids"]))
    ids=list(out.token_ids)
    if fixed:assert len(ids)==n,(len(ids),n)
    return dt,ids,out,len(prompt["prompt_token_ids"])
 try:
    for k,n in [("math",12),("portrait",1),("portrait",64)]:
        t=[]
        for i in range(7):
            dt,ids,o,l=run(k,n,fixed=True);t.append(dt)
        result["perf"][k+str(n)]={"input_tokens":l,"output_tokens":n,"first":t[0],"warm":t[1:]};save()
    for k,s in prompts:
        dt,ids,o,l=run(k,32)
        result["generation"][k]={"tokens":ids,"text":o.text,"input_len":l}
    save()
    ref=result if mode=="arbf" else json.loads(Path("arbf.json").read_text())
    for k,_ in prompts:
        ids=ref["generation"][k]["tokens"]; rows=[]
        for j,tok in enumerate(ids[:12]):
            _,pred,o,_=run(k,1,add=ids[:j],probs=10)
            lp=o.logprobs[0]
            rows.append(dict(top1=pred[0],ref=tok,lp={int(x):float(v.logprob) for x,v in lp.items()}))
        result["aligned"][k]=rows;save()
 finally:engine.close()
if __name__=="__main__":main()
