"""Persistent mapper transport; mapping policy remains in SharedSfM.update."""
from pathlib import Path
import json,subprocess,sys,time

class ResidentWorker:
    def __init__(self,root):
        self.root=Path(root).resolve();self.calls=[]
        self.error=(self.root/'resident_stderr.log').open('w')
        self.p=subprocess.Popen([sys.executable,str(Path(__file__).with_name('resident_worker.py')),str(self.root)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.error,text=True,bufsize=1)
        try:
            answer=json.loads(self.p.stdout.readline())
            if not answer.get('ready'):raise RuntimeError('mapper failed to initialize')
        except BaseException:
            self.close();raise

    def request(self,op,frame,source,log):
        start=time.perf_counter()
        self.p.stdin.write(json.dumps(dict(op=op,frame=frame,source=source,log=str(log)))+'\n');self.p.stdin.flush()
        line=self.p.stdout.readline()
        if not line:raise RuntimeError('resident worker exited; see '+str(self.root/'resident_stderr.log'))
        answer=json.loads(line)
        self.calls.append(dict(op=op,frame=frame,seconds=time.perf_counter()-start,worker_seconds=answer['seconds']))
        if not answer['ok']:raise RuntimeError(answer['error'])

    def close(self):
        try:
            if self.p.poll() is None:
                try:
                    self.p.stdin.write(json.dumps(dict(op='close'))+'\n');self.p.stdin.flush()
                    self.p.wait(timeout=30)
                except (BrokenPipeError,subprocess.TimeoutExpired):
                    self.p.terminate()
                    try:self.p.wait(timeout=5)
                    except subprocess.TimeoutExpired:self.p.kill();self.p.wait()
        finally:
            for stream in (self.p.stdin,self.p.stdout,self.error):
                if stream:stream.close()
