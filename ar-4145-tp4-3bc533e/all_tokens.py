import copy, json, os, sys
from pathlib import Path
from PIL import Image
from transformers import AutoTokenizer
from vllm_omni import Omni
from vllm_omni.diffusion.models.hunyuan_image3.prompt_utils import build_prompt_tokens, resolve_stop_token_ids

def main(mode):
    case = json.loads(Path("case.json").read_text())
    bf = json.loads(Path("bf16.json").read_text())
    ids = bf["token_ids"][1]
    model = os.environ["HY4145_MODEL"]
    tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    src = build_prompt_tokens(case["PROMPT"], tok, task="it2i", bot_task="think_recaption", sys_type="en_unified", num_images=2)
    images = [Image.open(f"input_1_{i}.png").convert("RGB") for i in range(2)]
    engine = Omni(model=model, deploy_config=mode+".yaml", trust_remote_code=True, enforce_eager=True)
    try:
        p = copy.deepcopy(engine.default_sampling_params_list[0])
        p.seed = case["SEED"]
        p.temperature = 0.
        p.max_tokens = 1
        p.prompt_logprobs = 5
        req = {"prompt":case["PROMPT"], "prompt_token_ids":list(src.token_ids)+ids, "use_system_prompt":src.system_prompt_type, "modalities":["text"], "multi_modal_data":{"image":images}}
        out = list(engine.generate(prompts=[req],sampling_params_list=[p]))[-1]
        context = list(out.prompt_token_ids)
        assert len(context) == bf["input_tokens"] + len(ids) and context[-len(ids):] == ids
        lp = out.prompt_logprobs
        assert lp and len(lp) == len(context)
        rows = []
        for i,(target,probs) in enumerate(zip(ids,lp[-len(ids):],strict=True)):
            assert target in probs
            top = sorted(probs,key=lambda k: probs[k].logprob,reverse=True)
            rows.append({"position":i,"target":target,"rank":probs[target].rank,"target_logprob":float(probs[target].logprob),"top5":top[:5]})
        Path(mode+"-all.json").write_text(json.dumps(rows))
    finally:
        engine.close()

if __name__ == "__main__":
    main(sys.argv[1])
