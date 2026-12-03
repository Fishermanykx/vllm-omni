import json,hashlib,math,statistics
from pathlib import Path
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity
def image(mode,index):
    with Image.open(f"dit-{mode}-{index}.png") as im:
        return np.asarray(im.convert("RGB"))
report={"modes":{}}
for m in ["bf16","mxfp8"]:
    times=json.loads(Path(f"dit-{m}-times.json").read_text());assert len(times)==5
    ranks=[json.loads(Path(f"dit-{m}-probe.flag.{r}.json").read_text()) for r in range(4)]
    assert all(sum(count for (_,_,ep),count in r["layers"] if ep==4)==32 for r in ranks)
    report["modes"][m]={"warmup_s":times[0],"warm_s":times[1:4],"median_s":statistics.median(times[1:4]),"mem_by_rank":ranks,"warm_rgb_sha256":[hashlib.sha256(image(m,i).tobytes()).hexdigest() for i in range(1,4)]}
a=image("bf16",1);b=image("mxfp8",1);d=a.astype(float)-b.astype(float);mse=np.mean(d*d)
report["rgb"]={"shape":a.shape,"mae":float(np.mean(abs(d))),"psnr_db":float(10*math.log10(255**2/mse)) if mse else None,"ssim":float(structural_similarity(a,b,data_range=255,channel_axis=2))}
Path("dit-results.json").write_text(json.dumps(report,indent=2))
