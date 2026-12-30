import os,time,resource,torch,soundfile as sf
from omnivoice import OmniVoice
torch.set_num_threads(os.cpu_count() or 4)
print('cpus',os.cpu_count(),'threads',torch.get_num_threads(),flush=True)
t0=time.time();model=OmniVoice.from_pretrained('k2-fsa/OmniVoice',device_map='cpu',dtype=torch.float32)
print('load',round(time.time()-t0,1),'ramMB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024,flush=True)
t=time.time();prompt=model.create_voice_clone_prompt(ref_audio='ref_synth.wav')
print('prompt',round(time.time()-t,1),flush=True)
text="Hom nay troi dep, chung ta cung nhau doc mot doan van ngan de do toc do sinh giong noi tren may tinh nay."
os.makedirs('out',exist_ok=True)
for steps in [32,16,8]:
  for rep in range(2):
    t=time.time();audio=model.generate(text=text,voice_clone_prompt=prompt,num_step=steps)
    gen=time.time()-t;dur=len(audio[0])/24000
    sf.write(f'out/bench_{steps}_{rep}.wav',audio[0],24000)
    print(f'steps={steps} rep={rep} audio={dur:.1f}s gen={gen:.1f}s ratio={gen/dur:.2f} ramMB={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024}',flush=True)
