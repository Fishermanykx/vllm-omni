import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

root = Path('/verify')
def ffprobe(path):
    return json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-show_streams','-show_format','-of','json',str(path)]))

def wave(path):
    cmd=['ffmpeg','-v','error','-i',str(path),'-map','0:a:0','-ac','1','-ar','48000','-f','f32le','-']
    return np.frombuffer(subprocess.check_output(cmd),dtype=np.float32)

for task in ('editing','avatar'):
    for sp in (1,2,4):
        path=root/f'{task}-sp{sp}-suite.mp4'
        record={'task':task,'sp':sp,'exit':(root/f'draft-{task}-{sp}.exit').read_text().strip()}
        if record['exit']=='0':
            subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(path),'-f','null','-'],check=True)
            data=ffprobe(path)
            v=next(st for st in data['streams'] if st['codec_type']=='video')
            record.update({name:v[name] for name in ('width','height','r_frame_rate','nb_read_frames','codec_name')})
            record['duration_s']=float(data['format']['duration'])
            record['sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
            assert int(v['nb_read_frames']) == (25 if task=='avatar' else 24)
            if task=='avatar':
                a=next(st for st in data['streams'] if st['codec_type']=='audio')
                y=wave(path); x=wave(root/'drive.wav')[:48000]
                lead=2000
                n=min(len(x),len(y)-lead)
                record['audio']={'codec':a['codec_name'],'sample_rate':int(a['sample_rate']),
                                 'duration_s':float(a['duration']), 'correlation_with_1s_input':float(np.corrcoef(x[:n],y[lead:lead+n])[0,1])}
                assert record['audio']['sample_rate']==48000 and record['audio']['duration_s']>=1.0
                assert record['audio']['correlation_with_1s_input']>0.98
                record['audio']['leading_silence_samples']=lead
        print(json.dumps(record),flush=True)
