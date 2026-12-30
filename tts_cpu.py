# Generic OmniVoice CPU reader. Private texts/ref are fetched at runtime
# from a private repo using Actions secret DATA_TOKEN; nothing private in this repo.
import os,re,sys,time,zipfile,resource
import torch, soundfile as sf
from omnivoice import OmniVoice
torch.set_num_threads(os.cpu_count() or 4)
steps=int(os.environ.get('NUM_STEP','8'))
parts=sys.argv[1:]
t0=time.time()
model=OmniVoice.from_pretrained('k2-fsa/OmniVoice',device_map='cpu',dtype=torch.float32)
print('model loaded',round(time.time()-t0,1),'threads',torch.get_num_threads(),'steps',steps,flush=True)
prompt=model.create_voice_clone_prompt(ref_audio='data/ref.wav')
for part in parts:
    text=open(f'data/texts/{part}.txt',encoding='utf-8').read().strip()
    sentences=re.split(r'(?<=[.!?…])\s+',text.replace('\n',' '))
    chunks=[];cur=''
    for s in sentences:
        s=s.strip()
        if not s: continue
        if len(cur)+len(s)+1<=220: cur=(cur+' '+s).strip()
        else:
            if cur: chunks.append(cur)
            while len(s)>220:
                cut=s.rfind(',',0,220)
                if cut<80: cut=220
                chunks.append(s[:cut+1].strip());s=s[cut+1:].strip()
            cur=s
    if cur: chunks.append(cur)
    outdir=f'out/chunks_{part}';os.makedirs(outdir,exist_ok=True)
    total=0;tg=time.time()
    for i,ch in enumerate(chunks):
        t=time.time();audio=model.generate(text=ch,voice_clone_prompt=prompt,num_step=steps)
        sf.write(f'{outdir}/{i:04d}.wav',audio[0],24000)
        dur=len(audio[0])/24000;total+=dur
        print(f'{part} {i+1}/{len(chunks)} audio={dur:.1f}s gen={time.time()-t:.1f}s',flush=True)
    gen=time.time()-tg
    print(f'{part} DONE chunks={len(chunks)} audio_sec={total:.1f} gen_sec={gen:.1f} ratio={gen/total:.2f}',flush=True)
    with zipfile.ZipFile(f'out/{part}_chunks.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(os.listdir(outdir)): z.write(os.path.join(outdir,f),f)
print('ALL DONE elapsed',round(time.time()-t0,1),flush=True)
