import hashlib,json,os,shutil,tempfile,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parent
BASE="https://raw.githubusercontent.com/GogiGoGi111/SeApocalypse-Art-Studio/main/updates/"
ALLOWED={"app.py","core.py","references.py","trainer.py","requirements.txt"}
def fetch(name):
    with urllib.request.urlopen(BASE+name,timeout=20) as r:
        return r.read(8*1024*1024)
def main():
    print("Checking updates...",flush=True)
    manifest=json.loads(fetch("manifest.json"))
    files=manifest["files"]
    if not isinstance(files,dict) or not set(files)<=ALLOWED:
        raise ValueError("Invalid update manifest")
    pending={}
    for name,digest in files.items():
        target=ROOT/name
        if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest()==digest:
            continue
        print("Downloading "+name,flush=True)
        data=fetch(name)
        if hashlib.sha256(data).hexdigest()!=digest:
            raise ValueError("Checksum mismatch: "+name)
        if name.endswith(".py"):
            compile(data,name,"exec")
        pending[name]=data
    if not pending:
        print("No updates available.",flush=True)
        return
    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        stage=Path(temp)
        originals={}
        for name,data in pending.items():
            target=ROOT/name
            originals[name]=target.read_bytes() if target.exists() else None
            (stage/name).write_bytes(data)
        backup=ROOT/"update_backups"
        backup.mkdir(exist_ok=True)
        import time
        snapshot=backup/str(time.time_ns())
        snapshot.mkdir()
        for name,data in originals.items():
            if data is not None: (snapshot/name).write_bytes(data)
        applied=[]
        try:
            for name in pending:
                os.replace(stage/name,ROOT/name)
                applied.append(name)
        except Exception:
            for name in applied:
                data=originals[name]
                if data is None: (ROOT/name).unlink()
                else: (ROOT/name).write_bytes(data)
            raise
    print("Update applied: "+str(manifest["version"]),flush=True)
if __name__=="__main__":
    try: main()
    except Exception as e:
        print("Update skipped: "+str(e),flush=True)
