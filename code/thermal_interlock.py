#!/usr/bin/env python
"""Pause only this project's single-GPU inference workers near the 65C user limit.

SIGSTOP stops host submission of new CUDA work while preserving the request and
CUDA context; queued kernels drain. SIGCONT resumes the same inference. This is
a software backstop, not a hardware temperature guarantee. No other GPU/process
is eligible: workers must be children of validated project server PID files.
"""
import argparse
import json
import os
import signal
import subprocess
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
stopping=False


def workers():
    found={}
    for gpu in (0,1):
        for file in (ROOT/'logs').glob(f'confagent_gpu{gpu}_port1800*.pid'):
            server=int(file.read_text().strip())
            parent=Path(f'/proc/{server}')
            try:
                cmd=parent.joinpath('cmdline').read_bytes().replace(b'\0',b' ')
                env=parent.joinpath('environ').read_bytes().split(b'\0')
                if str(ROOT/'models').encode() not in cmd or b'vllm' not in cmd:continue
                if f'CUDA_VISIBLE_DEVICES={gpu}'.encode() not in env:continue
                children=parent.joinpath(f'task/{server}/children').read_text().split()
                for child in children:
                    p=Path('/proc')/child
                    name=p.joinpath('comm').read_text()
                    if name.startswith('VLLM::EngineCor') and p.stat().st_uid==os.getuid():
                        found[gpu]=int(child)
            except (FileNotFoundError,ProcessLookupError,PermissionError):continue
    return found


def main():
    global stopping
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inspect',action='store_true')
    args=parser.parse_args()
    owned=workers()
    if args.inspect:
        print(json.dumps(owned));return
    if set(owned)!={0,1}:raise RuntimeError(f'Cannot identify both managed workers safely: {owned}')
    out=ROOT/'outputs/confidence_v1'
    out.joinpath('thermal_interlock.pid').write_text(str(os.getpid()))
    def stop(signum,frame):
        global stopping
        stopping=True
    signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop)
    paused=set()
    def event(kind,gpu,pid,temp):
        row={'time':time.time(),'event':kind,'gpu':gpu,'worker_pid':pid,'temperature':temp}
        with out.joinpath('thermal_interlock.jsonl').open('a')as f:f.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
    try:
        while not stopping:
            raw=subprocess.run(['nvidia-smi','-i','0,1','--query-gpu=index,temperature.gpu',
                                '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5)
            raw.check_returncode()
            temperatures={int(g):int(t) for line in raw.stdout.splitlines() for g,t in [line.split(',')]}
            for gpu,pid in owned.items():
                if not Path(f'/proc/{pid}').exists():raise RuntimeError(f'Managed worker exited: {pid}')
                temp=temperatures[gpu]
                if temp>=63 and gpu not in paused:
                    os.kill(pid,signal.SIGSTOP);paused.add(gpu);event('pause_worker',gpu,pid,temp)
                elif temp<=55 and gpu in paused:
                    os.kill(pid,signal.SIGCONT);paused.remove(gpu);event('resume_worker',gpu,pid,temp)
            time.sleep(1)
    finally:
        for gpu in paused:
            try:os.kill(owned[gpu],signal.SIGCONT)
            except ProcessLookupError:pass


if __name__=='__main__':main()
