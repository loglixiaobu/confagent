#!/usr/bin/env python
"""Resume the bounded course-project pipeline inside tmux; clean up owned GPUs."""
from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[1]
NAMES={'prepare':'检查固定任务与校准器','tests':'接口和流程测试','gpu_start':'启动 GPU 2、3 与温控',
       'collect':'继续完成 20 个新任务','review':'复核二元标签与任务结果',
       'gpu_stop':'关闭本轮 GPU 服务','evaluate':'计算指标并生成英文图表',
       'package':'生成第二阶段交接包','complete':'全部完成'}


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')


class Queue:
    def __init__(self,out,timeout_hours):
        self.out=Path(out).resolve();self.out.mkdir(parents=True,exist_ok=True)
        (self.out/'queue_logs').mkdir(exist_ok=True)
        self.status={'status':'running','started_at':now(),'updated_at':now(),'stage':None,'stages':[],
                     'scope':'course project; fixed 20 test tasks; no automatic task expansion',
                     'gpu_policy':'physical GPU 2/3 only; pause at 62 C, resume at 54 C, emergency shutdown at 65 C'}
        self.deadline=time.monotonic()+timeout_hours*3600
        self.child=None
        self.gpu_started=False

    def save(self):
        self.status['updated_at']=now()
        temporary=self.out/'queue_status.tmp'
        temporary.write_text(json.dumps(self.status,ensure_ascii=False,indent=2)+'\n')
        temporary.replace(self.out/'queue_status.json')
        progress={}
        if (self.out/'progress.json').exists():progress=json.loads((self.out/'progress.json').read_text())
        lines=['# 夜间任务总览','',f"状态：**{self.status['status']}**；更新：{self.status['updated_at']}。",
               f"当前步骤：{NAMES.get(self.status['stage'],self.status['stage'])}。",
               f"采集进度：{progress.get('tasks_completed',0)}/20 个任务，{progress.get('calls',0)} 次已完成任务中的调用。",'',
               '| 队列任务 | 状态 | 日志 |','|---|---|---|']
        for row in self.status['stages']:
            lines.append(f"| {NAMES.get(row['name'],row['name'])} | {row['status']} | [日志](queue_logs/{row['log']}) |")
        if self.status.get('error'):lines+=['','**中断原因：**'+self.status['error']]
        if self.status.get('cleanup_error'):lines+=['','**资源清理提示：**'+self.status['cleanup_error']]
        if self.status['status']=='complete':
            m=json.loads((self.out/'metrics.json').read_text())
            lines+=['',f"完成 {m['test_tasks']} 个新任务、{m['test_calls']} 个调用。按自动规则和同模型复核口径："
                       f"{m['correct_calls']} 正、{m['incorrect_calls']} 负；任务完成 {m['task_completed']}/{m['test_tasks']}。",'',
                    '结果见[验收报告](验收结果.md)；交接见[交接说明](../../handoff_stage1/README.md)和[交接压缩包](../../第一阶段交接包.zip)。',
                    '标签为课程设计用的暂定自动标签；原标签与全部修订理由均已保留。']
        else:
            lines+=['','全部完成后，本页会链接验收报告、英文图表和交接包。若失败，修复原因后重跑同一脚本，缓存会保留。']
        (self.out/'夜间任务总览.md').write_text('\n'.join(lines)+'\n')

    def run(self,name,command):
        if time.monotonic()>=self.deadline:raise TimeoutError('Queue reached its fixed wall-time limit')
        self.status['stage']=name
        row={'name':name,'status':'running','started_at':now(),'log':name+'.log'}
        self.status['stages'].append(row);self.save()
        print(now(),NAMES[name],flush=True)
        env=dict(os.environ,PYTHONUNBUFFERED='1',MPLBACKEND='Agg')
        try:
            with (self.out/'queue_logs'/row['log']).open('a') as log:
                log.write('\nRun started '+now()+'\n');log.flush()
                self.child=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env=env)
                while self.child.poll() is None:
                    if time.monotonic()>=self.deadline:raise TimeoutError('Queue reached its fixed wall-time limit')
                    self.save();time.sleep(5)
                code=self.child.returncode
                self.child=None
                if code:raise RuntimeError(f'{name} exited {code}; see queue_logs/{row["log"]}')
            row.update(status='complete',finished_at=now());self.save()
        except BaseException:
            if self.child and self.child.poll() is None:
                self.child.terminate()
                try:self.child.wait(timeout=15)
                except subprocess.TimeoutExpired:self.child.kill();self.child.wait()
            self.child=None
            row.update(status='failed',finished_at=now());self.save()
            raise

    def cleanup(self):
        if not self.gpu_started:return
        try:
            result=subprocess.run([sys.executable,'code/confidence_gpu_services.py','--action','stop',
                '--out-dir',str(self.out)],cwd=ROOT,capture_output=True,text=True,timeout=60)
            (self.out/'queue_logs/emergency_cleanup.log').write_text(result.stdout+result.stderr)
            if result.returncode:raise RuntimeError('GPU cleanup failed; inspect emergency_cleanup.log')
        except Exception as exc:
            self.status['cleanup_error']=str(exc)
        finally:
            self.gpu_started=False

    def execute(self):
        py=sys.executable; out=['--out-dir',str(self.out)]
        try:
            self.run('prepare',[py,'code/course_delivery.py','prepare',*out])
            self.run('tests',[py,'-m','unittest','discover','-s','tests','-p','test_*handoff*.py','-v'])
            # The supervisor checks idle devices and owns only this run's processes.
            self.gpu_started=True
            self.run('gpu_start',[py,'code/confidence_gpu_services.py','--action','start',*out])
            self.run('collect',[py,'-u','code/course_delivery.py','collect',*out])
            self.run('review',[py,'-u','code/review_course_delivery.py',*out])
            self.run('gpu_stop',[py,'code/confidence_gpu_services.py','--action','stop',*out])
            self.gpu_started=False
            self.run('evaluate',[py,'code/evaluate_course_delivery.py',*out])
            self.run('package',[py,'code/build_stage1_handoff.py',*out])
            self.status.update(status='complete',stage='complete',finished_at=now())
        except BaseException as exc:
            self.status.update(status='failed',error=type(exc).__name__+': '+str(exc),finished_at=now())
            print(self.status['error'],flush=True)
        finally:
            self.cleanup();self.save()
        return 0 if self.status['status']=='complete' else 1


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out-dir',type=Path,default=ROOT/'outputs/confidence_delivery_v2')
    p.add_argument('--timeout-hours',type=float,default=6.)
    a=p.parse_args()
    if not 0<a.timeout_hours<=12:p.error('timeout-hours must be in (0,12]')
    a.out_dir.mkdir(parents=True,exist_ok=True)
    with (a.out_dir/'.queue.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit('Another queue is already running for this output directory')
        queue=Queue(a.out_dir,a.timeout_hours)
        def interrupted(*_):raise KeyboardInterrupt('Queue interrupted; preserving checkpoints')
        for sig in (signal.SIGTERM,signal.SIGHUP,signal.SIGINT):signal.signal(sig,interrupted)
        raise SystemExit(queue.execute())
