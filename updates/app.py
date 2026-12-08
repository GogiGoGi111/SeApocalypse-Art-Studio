import tkinter as tk
from tkinter import ttk,filedialog,messagebox
from PIL import Image,ImageOps,ImageTk,ImageGrab
from core import *
from references import references
import threading,time,traceback,uuid,queue,os
import sys,subprocess,importlib.util
if importlib.util.find_spec('peft') is None:
 subprocess.check_call([sys.executable,'-m','pip','install','--no-deps','peft==0.13.2'])
pipe=None
active_lora=None
session=None
MODEL='stabilityai/stable-diffusion-xl-base-1.0'
def prepare_source(photo,view,size,report):
 import numpy as np
 import math
 im=Image.open(photo).convert('RGBA')
 if im.getchannel('A').getextrema()[0]==255:
  im=cut(im,report)
 alpha=im.getchannel('A')
 box=alpha.point(lambda p:255 if p>=128 else 0).getbbox()
 if not box:raise ValueError('No foreground detected')
 im=im.crop(box)
 if view=='원화':
  y,x=np.where(np.asarray(im.getchannel('A'))>=128)
  if len(x)>100:
   vals,vecs=np.linalg.eigh(np.cov(np.stack([x,y])))
   axis=vecs[:,-1]
   angle=(math.degrees(math.atan2(axis[1],axis[0]))+90)%180-90
   if vals[-1]>3*max(vals[0],1) and abs(angle)<=40:
    im=im.rotate(angle,resample=Image.Resampling.BICUBIC,expand=True)
    im=im.crop(im.getchannel('A').getbbox())
 bg=Image.new('RGBA',im.size,(35,42,52,255))
 bg.alpha_composite(im)
 return ImageOps.pad(bg.convert('RGB'),size,color=(35,42,52))
def generate(photo,view,grade,seed,strength,scale,report):
 global pipe,active_lora
 import torch
 from diffusers import StableDiffusionXLImg2ImgPipeline
 if not torch.cuda.is_available(): raise RuntimeError('NVIDIA CUDA 필요')
 if pipe is None:
  report('모델 다운로드 / 로딩')
  p=StableDiffusionXLImg2ImgPipeline.from_pretrained(MODEL,torch_dtype=torch.float16,variant='fp16',use_safetensors=True)
  p.enable_model_cpu_offload();p.enable_vae_tiling();pipe=p
 report('LoRA 적용')
 model=ROOT/'style_training'/'active.txt'
 if not model.exists():raise RuntimeError('먼저 그림체 학습 필요')
 selected=Path(model.read_text('utf-8').strip())
 if not selected.is_file():raise RuntimeError('학습 모델 파일 없음')
 if active_lora!=selected:
  if active_lora is not None:pipe.unload_lora_weights()
  active_lora=None
  pipe.load_lora_weights(str(selected.parent),weight_name=selected.name);active_lora=selected
 adapters=pipe.get_list_adapters().get('unet',[])
 if adapters:pipe.set_adapters(adapters,adapter_weights=[scale]*len(adapters))
 size=(768,768) if view in ('정면','후면') else (1024,512)
 source=prepare_source(photo,view,size,report)
 direction={'원화':'left facing side profile','정면':'orthographic front head-on view','후면':'orthographic rear tail-on view'}[view]
 prompt=f'seapocalypse_style, single fish, {direction}, accurate anatomy, slightly open mouth, low-poly 3D mesh, pixel clusters, matte surface, soft diffuse light, stepped shading, muted natural colors, full body, plain background, {GRADES[grade]}'
 report('이미지 생성')
 def callback(p,i,t,k):
  report('이미지 생성',i+1,p.num_timesteps);return k
 return pipe(prompt=prompt,negative_prompt='photorealistic, flat vector, outline, glow, bloom, harsh specular, cast shadow, extra fins, text, multiple fish, cropped, noise, closed mouth, metallic glare, hard shadows, excessive triangles, jagged silhouette',image=source,strength=strength,num_inference_steps=32,guidance_scale=5.0,callback_on_step_end=callback,generator=torch.Generator('cpu').manual_seed(seed)).images[0]
def cut(img,report):
 global session
 report('배경 제거 모델 준비')
 from rembg import remove,new_session
 if session is None:session=new_session('u2net',providers=['CPUExecutionProvider'])
 report('배경 제거')
 out=remove(img.convert('RGB'),session=session).convert('RGBA')
 from PIL import ImageFilter
 alpha=out.getchannel('A')
 out.putalpha(alpha.filter(ImageFilter.GaussianBlur(0.55)))
 return out
class App:
 def __init__(self,r):
  self.r=r;r.title('SeApocalypse Art Studio — v0.10.3');self.busy=False;self.img=None;self.job=None;self.p=None;self.events=queue.Queue();self.buttons=[];self.inputs=[];self.phase=None
  self.name=tk.StringVar();self.grade=tk.StringVar(value='대형');self.photo=tk.StringVar();self.seed=tk.StringVar(value='42');self.strength=tk.DoubleVar(value=.45);self.scale=tk.DoubleVar(value=.65);self.status=tk.StringVar(value='어종명 입력 후 시작');self.clock=tk.StringVar(value='대기')
  f=ttk.Frame(r,padding=10);f.pack(fill='both',expand=True);f.columnconfigure(1,weight=1)
  for i,(label,var) in enumerate([('어종명',self.name),('크기 등급',self.grade),('실제 생물 사진',self.photo),('시드',self.seed)]):
   ttk.Label(f,text=label).grid(row=i,column=0,sticky='w')
   w=ttk.Combobox(f,textvariable=var,values=list(GRADES),state='readonly') if i==1 else ttk.Entry(f,textvariable=var,width=50)
   w.grid(row=i,column=1,sticky='ew');self.inputs.append((w,'readonly' if i==1 else 'normal'))
  tools=ttk.Frame(f);tools.grid(row=2,column=2)
  self.button(tools,'선택',self.select_photo);self.button(tools,'Ctrl+V',self.paste)
  for i,(label,var) in enumerate([('형태 변경 강도',self.strength),('LoRA 화풍 강도',self.scale)],4):
   ttk.Label(f,text=label).grid(row=i,column=0);w=ttk.Scale(f,from_=.2,to=.85,variable=var);w.grid(row=i,column=1,sticky='ew');self.inputs.append((w,'normal'))
  b=ttk.Frame(f);b.grid(row=6,column=0,columnspan=3)
  for label,fn in [('프로젝트 시작 / 재개',self.start),('생성',self.make),('외부 이미지',self.load),('배경 제거',self.remove),('승인',self.approve),('ZIP',self.pack),('그림체 학습',self.train),('학습 모델 선택',self.choose)]:self.button(b,label,fn)
  self.cancel_button=ttk.Button(b,text='작업 취소',command=self.stop,state='disabled');self.cancel_button.pack(side='left')
  previews=ttk.Frame(f);previews.grid(row=7,column=0,columnspan=3,sticky='ew')
  self.preview=ttk.Label(previews,text='생성 결과');self.preview.pack(side='left',expand=True)
  self.reference=ttk.Label(previews,text='실제 생물 사진');self.reference.pack(side='left',expand=True)
  self.bar=ttk.Progressbar(f,maximum=100);self.bar.grid(row=8,column=0,columnspan=3,sticky='ew')
  ttk.Label(f,textvariable=self.clock).grid(row=9,column=0,columnspan=3)
  ttk.Label(f,textvariable=self.status,wraplength=900).grid(row=10,column=0,columnspan=3)
  self.log=tk.Text(f,height=5,width=90,state='disabled');self.log.grid(row=11,column=0,columnspan=3,sticky='ew')
  self.settings=ROOT/'studio_settings.json';self.restore();r.bind_all('<Control-v>',self.paste,add='+');r.protocol('WM_DELETE_WINDOW',self.close);r.after(100,self.poll)
 def button(self,parent,label,fn):
  b=ttk.Button(parent,text=label,command=fn);b.pack(side='left');self.buttons.append(b)
 def restore(self):
  try:
   s=json.loads(self.settings.read_text('utf-8'))
   for k in ('name','grade','photo','seed','strength','scale'):
    if k in s:getattr(self,k).set(s[k])
   self.photo_preview()
  except Exception:pass
 def save(self):
  s={k:getattr(self,k).get() for k in ('name','grade','photo','seed','strength','scale')}
  tmp=self.settings.with_suffix('.tmp');tmp.write_text(json.dumps(s,ensure_ascii=False),'utf-8');os.replace(tmp,self.settings)
 def close(self):
  if self.busy:
   self.stop();return
  self.save();self.r.destroy()
 def photo_preview(self):
  if Path(self.photo.get()).is_file():
   im=Image.open(self.photo.get()).copy();im.thumbnail((300,300));self.ref_tk=ImageTk.PhotoImage(im);self.reference.configure(image=self.ref_tk)
 def select_photo(self):
  p=filedialog.askopenfilename()
  if p:self.photo.set(p);self.photo_preview();self.save()
 def paste(self,event=None):
  if self.busy:return
  im=ImageGrab.grabclipboard()
  if isinstance(im,Image.Image):
   folder=ROOT/'clipboard';folder.mkdir(exist_ok=True);p=folder/(uuid.uuid4().hex+'.png');im.save(p);self.photo.set(str(p));self.photo_preview();self.save();return 'break'
 def append(self,msg):
  self.log.configure(state='normal');self.log.insert('end',msg+'\n');self.log.see('end');self.log.configure(state='disabled')
 def report(self,msg,n=None,total=None):
  if self.cancel.is_set():raise RuntimeError('작업 취소')
  self.events.put(('progress',msg,n,total))
 def stop(self):
  if self.busy:self.cancel.set();self.status.set('취소 요청 — 현재 처리 단계 종료 대기')
 def lock(self,value):
  self.busy=value
  for b in self.buttons:b.configure(state='disabled' if value else 'normal')
  for w,state in self.inputs:w.configure(state='disabled' if value else state)
  self.cancel_button.configure(state='normal' if value else 'disabled')
 def work(self,fn,done):
  if self.busy:return
  self.save();self.cancel=threading.Event();self.started=time.monotonic();self.phase=None;self.phase_name=None;self.done=done;self.lock(True);self.bar.configure(mode='indeterminate');self.bar.start(12)
  def task():
   try:
    result=fn()
    if self.cancel.is_set():raise RuntimeError('작업 취소')
    self.events.put(('done',result))
   except Exception as e:self.events.put(('error',str(e),traceback.format_exc()))
  threading.Thread(target=task,daemon=True).start()
 def poll(self):
  try:
   for _ in range(200):
    try:event=self.events.get_nowait()
    except queue.Empty:break
    kind=event[0]
    if kind=='progress':
     _,msg,n,total=event;now=time.monotonic();self.append(msg if n is None else f'{msg} {n}/{total}')
     if not self.cancel.is_set():self.status.set(msg)
     if n is not None and total and 0<=n<=total:
      if self.phase is None or self.phase_name!=msg or self.phase[1]!=total or n<self.phase[0]:self.phase=(n,total,now,n,now)
      else:self.phase=(n,total,self.phase[2],self.phase[3],now)
      self.bar.stop();self.bar.configure(mode='determinate',value=100*n/total)
     elif self.phase_name!=msg:
      self.phase=None;self.bar.configure(mode='indeterminate');self.bar.start(12)
     self.phase_name=msg
    else:
     self.bar.stop();self.lock(False);elapsed=int(time.monotonic()-self.started)
     self.bar.configure(mode='determinate',value=100 if kind=='done' else 0)
     self.clock.set(f'{"완료" if kind=="done" else "중단"} | 총 {elapsed}초')
     if kind=='done':self.done(event[1])
     else:self.error(event[1],event[2])
   if self.busy:
    elapsed=int(time.monotonic()-self.started);eta='현재 단계 시간 측정 중 / 전체 미확정'
    if self.phase:
     n,total,t0,n0,t1=self.phase;eta=f'현재 단계 {n}/{total} ({100*n/total:.1f}%)'
     if n>n0:eta+=f' | 단계 남은 시간 약 {int((t1-t0)/(n-n0)*(total-n))}초'
    self.clock.set(f'경과 {elapsed//60}분 {elapsed%60:02d}초 | {eta}')
  except Exception as e:self.error(str(e),traceback.format_exc())
  finally:self.r.after(100,self.poll)
 def error(self,msg,detail=''):
  with (ROOT/'artstudio_errors.log').open('a',encoding='utf-8') as f:f.write(time.strftime('%Y-%m-%d %H:%M:%S')+' '+msg+'\n'+detail+'\n')
  self.status.set(msg.splitlines()[0]);self.append(msg)
  if '취소' not in msg:
   threading.Thread(target=self.send_error,args=(msg,),daemon=True).start()
 def send_error(self,msg):
  import re,subprocess,shutil
  gh=shutil.which('gh')
  if not gh:return
  # Only fixed diagnostic categories; never upload raw logs or paths.
  categories=[('ResolutionImpossible','dependency resolution conflict'),('numpy.core.multiarray','NumPy ABI failure'),('CUDA out of memory','CUDA out of memory'),('CUDA unavailable','CUDA unavailable'),('학습 라이브러리 설치 실패','training dependency installation failed')]
  tags=[label for key,label in categories if key.lower() in msg.lower()]
  if not tags:tags=['unclassified application error']
  body='Art Studio v0.9; '+', '.join(tags)
  try:
   p=subprocess.run([gh,'issue','create','--repo','GogiGoGi111/SeApocalypse-Art-Studio','--title','Art Studio automatic error report','--body',body],capture_output=True,text=True,timeout=30)
   with (ROOT/'artstudio_errors.log').open('a',encoding='utf-8') as f:f.write('GitHub report: '+('sent' if p.returncode==0 else 'failed')+'\n')
  except Exception:pass
 def start(self):
  try:self.p=Project(self.name.get().strip());self.img=None;self.preview.configure(image='');self.save();self.status.set('다음 단계: '+str(self.p.next()))
  except Exception as e:self.error(str(e))
 def check(self):
  if self.p is None:raise ValueError('프로젝트 시작 필요')
  v=self.p.next()
  if not v:raise ValueError('모든 단계 승인됨')
  gh,_=guideline();return v,gh
 def show(self,img,v,gh):
  self.img=img;self.job=(v,gh);im=img.copy();im.thumbnail((600,360));self.tkimg=ImageTk.PhotoImage(im);self.preview.configure(image=self.tkimg);self.status.set(v+' 검토 후 승인')
 def make(self):
  try:
   v,gh=self.check();grade=self.grade.get();references(grade);seed=int(self.seed.get());strength=self.strength.get();scale=self.scale.get()
   photo=self.photo.get() if v=='원화' else str(self.p.path('원화'))
   if not Path(photo).is_file():raise ValueError('실제 생물 사진 필요')
   def fn():
    if v=='우측면':return ImageOps.mirror(Image.open(self.p.path('좌측면')).convert('RGBA'))
    if v=='좌측면':return cut(Image.open(photo),self.report)
    im=generate(photo,v,grade,seed,strength,scale,self.report)
    return cut(im,self.report)
   self.work(fn,lambda im:self.show(im,v,gh))
  except Exception as e:self.error(str(e))
 def load(self):
  try:
   v,gh=self.check()
   if v=='우측면':raise ValueError('우측면은 자동 반전만 허용')
   p=filedialog.askopenfilename()
   if p:self.show(Image.open(p).copy(),v,gh)
  except Exception as e:self.error(str(e))
 def remove(self):
  try:
   v,gh=self.check()
   if self.img is None or self.job!=(v,gh) or v=='우측면':raise ValueError('현재 후보 이미지 필요')
   im=self.img.copy();self.work(lambda:cut(im,self.report),lambda x:self.show(x,v,gh))
  except Exception as e:self.error(str(e))
 def approve(self):
  try:
   v,gh=self.check()
   if self.img is None or self.job!=(v,gh):raise ValueError('현재 후보 필요')
   if messagebox.askyesno('승인','형태, 방향, 색상, 도트, 광원 및 외곽 픽셀을 확인했습니까?'):
    self.p.approve(v,self.img,gh);self.img=None;self.status.set('다음 단계: '+str(self.p.next()))
  except Exception as e:self.error(str(e))
 def pack(self):
  try:
   if self.p is None:raise ValueError('프로젝트 시작 필요')
   self.work(self.p.pack,lambda p:self.status.set('ZIP 완료: '+str(p)))
  except Exception as e:self.error(str(e))
 def choose(self):
  p=filedialog.askopenfilename(filetypes=[('LoRA','*.safetensors')])
  if p:
   folder=ROOT/'style_training';folder.mkdir(exist_ok=True);(folder/'active.txt').write_text(p,'utf-8');self.status.set('학습 모델 선택 완료')
 def train(self):
  from trainer import train
  def fn():
   global pipe,active_lora
   pipe=None;active_lora=None
   import gc,torch,re
   gc.collect();torch.cuda.empty_cache()
   folder=ROOT/'style_training';folder.mkdir(exist_ok=True)
   phase='학습 준비'
   def log(msg):
    nonlocal phase
    with (folder/'training.log').open('a',encoding='utf-8') as f:f.write(msg+'\n')
    if msg.startswith('단계:'):phase=msg
    m=re.search(r'(\d+)\s*/\s*(\d+)\s*\[',msg)
    if m:self.report(phase,*map(int,m.groups()))
    else:self.report(phase)
   return train(log,self.cancel)
  def done(model):
   (ROOT/'style_training'/'active.txt').write_text(str(model),'utf-8');self.status.set('학습 완료 — 모델 자동 적용: '+str(model))
  self.work(fn,done)
if __name__=='__main__':
 r=tk.Tk();App(r);r.mainloop()
