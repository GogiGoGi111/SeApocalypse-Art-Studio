from pathlib import Path
from io import BytesIO
import subprocess, sys, os, time, json, threading, shutil
from collections import deque
from PIL import Image
from references import KNOWN
from core import ROOT, guideline
from docx import Document
BASE='stabilityai/stable-diffusion-xl-base-1.0'
ITEMS={'rId12':'anchovy','rId13':'mackerel','rId27':'flounder','rId20':'swordfish','rId16':'great white shark','rId17':'viperfish','rId19':'ribbonfish','rId28':'hairtail'}
def prepare():
 if guideline()[0]!=KNOWN: raise ValueError('기획 문서 변경: 학습 자료 재검증 필요')
 d=Document(ROOT/'guideline.docx'); folder=ROOT/'style_training'/'dataset'; folder.mkdir(parents=True,exist_ok=True)
 for k,name in ITEMS.items():
  im=Image.open(BytesIO(d.part.related_parts[k].blob)).convert('RGB'); im.save(folder/(k+'.png')); (folder/(k+'.txt')).write_text('seapocalypse_style, '+name+', single fish, side view, dark navy background, low poly 3d game asset, stepped pixel texture',encoding='utf-8')
 config=folder.parent/'dataset.toml'; config.write_text('[general]\ncaption_extension = ".txt"\n[[datasets]]\nresolution = 512\nbatch_size = 1\nenable_bucket = true\nmin_bucket_reso = 256\nmax_bucket_reso = 1024\n[[datasets.subsets]]\nimage_dir = '+json.dumps(folder.as_posix(),ensure_ascii=False)+'\nnum_repeats = 10\n',encoding='utf-8'); return config

def train(log,cancelled):
 log('단계: 승인 학습 자료 준비')
 config=prepare(); work=config.parent; repo=work/'sd-scripts'; env=work/'venv'; py=env/'Scripts'/'python.exe'; out=work/'models'/time.strftime('%Y%m%d-%H%M%S'); out.mkdir(parents=True)
 def check():
  if cancelled.is_set(): raise RuntimeError('학습 취소')
 def run(args,cwd=None,label='실행'):
  check(); log('단계: '+label)
  p=subprocess.Popen(list(map(str,args)),cwd=cwd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding='utf-8',errors='replace',env={**os.environ,'PYTHONUNBUFFERED':'1','PYTHONUTF8':'1','PYTHONIOENCODING':'utf-8','HF_HUB_DISABLE_SYMLINKS_WARNING':'1','PIP_DISABLE_PIP_VERSION_CHECK':'1'})
  def stop():
   while p.poll() is None:
    if cancelled.wait(.3):
     if os.name=='nt': subprocess.run(['taskkill','/PID',str(p.pid),'/T','/F'],capture_output=True)
     else: p.terminate()
     return
  threading.Thread(target=stop,daemon=True).start()
  tail=deque(maxlen=20)
  for line in p.stdout:
   tail.append(line.rstrip()); log(line.rstrip())
  rc=p.wait(); check()
  if rc: raise RuntimeError(label+' 실패 (종료 코드 '+str(rc)+')\n'+'\n'.join(tail)+'\n로그: '+str(work/'training.log'))
 if not (repo/'sdxl_train_network.py').is_file():
  import urllib.request,zipfile,tempfile
  log('단계: 공개 학습 엔진 다운로드')
  with tempfile.TemporaryDirectory(dir=work) as temp:
   z=Path(temp)/'engine.zip'
   def hook(b,bs,total):
    check()
    if total>0: log(f'다운로드 {min(b*bs,total)}/{total} [bytes]')
   urllib.request.urlretrieve('https://github.com/kohya-ss/sd-scripts/archive/refs/tags/v0.9.1.zip',z,reporthook=hook)
   with zipfile.ZipFile(z) as f: f.extractall(temp)
   check()
   if repo.exists(): raise RuntimeError('불완전한 학습 엔진 폴더: '+str(repo))
   (Path(temp)/'sd-scripts-0.9.1').rename(repo)
 if not py.exists(): run([sys.executable,'-m','venv',env],label='학습 가상환경 생성')
 marker=env/'ready_numpy126_v09'
 constraints=work/'constraints-v06.txt'
 constraints.write_text('numpy==1.26.4\npandas==2.2.3\nopencv-python==4.8.1.78\nopencv-python-headless==4.11.0.86\nopencv-contrib-python==4.11.0.86\nopencv-contrib-python-headless==4.11.0.86\n',encoding='utf-8')
 probe=[py,'-c',"import numpy, cv2, torch, torchvision, transformers, diffusers, accelerate; from PIL import Image; assert numpy.__version__ == '1.26.4'; assert torch.cuda.is_available(), 'CUDA unavailable'; print('NumPy',numpy.__version__,'OpenCV',cv2.__version__,'GPU',torch.cuda.get_device_name(0))"]
 def repair():
  run([py,'-m','pip','install','torch==2.6.0','torchvision==0.21.0','--index-url','https://download.pytorch.org/whl/cu124'],label='PyTorch CUDA 설치 확인')
  run([py,'-m','pip','install','-c',constraints,'-r',repo/'requirements.txt'],repo,label='학습 라이브러리 설치')
  run([py,'-m','pip','install','-c',constraints,'numpy==1.26.4'],label='NumPy 호환 버전 설치')
 if not marker.exists(): repair()
 try: run(probe,repo,label='학습 라이브러리 및 GPU 사전 검사')
 except RuntimeError:
  check()
  if not marker.exists(): raise
  marker.unlink()
  repair()
  run(probe,repo,label='복구 후 호환성 검사')
 marker.touch()
 run([py,repo/'sdxl_train_network.py','--pretrained_model_name_or_path',BASE,'--dataset_config',config,'--output_dir',out,'--output_name','seapocalypse','--save_model_as','safetensors','--network_module','networks.lora','--network_dim','8','--network_alpha','4','--network_train_unet_only','--learning_rate','0.0001','--optimizer_type','Adafactor','--optimizer_args','relative_step=False','scale_parameter=False','warmup_init=False','--lr_scheduler','constant','--max_train_steps','400','--save_every_n_steps','100','--mixed_precision','fp16','--save_precision','fp16','--no_half_vae','--gradient_checkpointing','--cache_latents','--cache_text_encoder_outputs','--sdpa','--seed','42'],repo,label='SDXL 모델 준비 및 LoRA 학습')
 model=out/'seapocalypse.safetensors'
 if not model.is_file(): raise RuntimeError('학습 모델 출력 없음')
 return model
