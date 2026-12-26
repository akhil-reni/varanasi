#!/usr/bin/env python3
"""queue for Blender: at most 2 at once (1 with --heavy, which takes both slots), first come first served. usage: tools/bl.py [--heavy] <blender args...>"""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'..'))
import fcntl,subprocess,sys,time,os,glob
a=sys.argv[1:]; urg=a[:1]==['--urgent']; top=a[:1]==['--first'] or urg; a=a[top:]; heavy=a[:1]==['--heavy']; a=a[heavy:]      # --first: only when the coordinator says so
D=(LANKA+'/tools/'); f=[open(D+'.slot'+str(i),'w') for i in(0,1)]
os.makedirs(D+'.tickets',exist_ok=True); me=D+'.tickets/%020d_%d'%(time.time_ns()*(not top)+(top and time.time_ns()//(100 if urg else 10)),os.getpid()); open(me,'w').close()
def alive(p):
    try: os.kill(int(p.rsplit('_',1)[1]),0); return True
    except ProcessLookupError: return False
    except Exception: return True
def first():
    for t in sorted(glob.glob(D+'.tickets/*')):
        if t==me: return True
        if alive(t): return False
        try: os.unlink(t)                      # ticket of a process that no longer exists
        except FileNotFoundError: pass
    return True
held=[]
try:
    while True:
        if first():
            for i in(0,1):
                if i in held: continue
                try: fcntl.flock(f[i],fcntl.LOCK_EX|fcntl.LOCK_NB); held.append(i)
                except BlockingIOError: continue
                if not heavy: break
            if len(held)>=(2 if heavy else 1): break
        else:                                  # somebody more urgent came: give back a half-taken pair, otherwise two heavy jobs wait for each other forever
            while held: fcntl.flock(f[held.pop()],fcntl.LOCK_UN)
        time.sleep(1)
finally:
    try: os.unlink(me)
    except FileNotFoundError: pass
import re
def cpu(pid):
    r=subprocess.run(['ps','-o','time=','-p',str(pid)],capture_output=True,text=True).stdout.strip(); t=0.
    for x in re.split('[-:]',r) if r else []: t=t*60+float(x)
    return t
def gpu(): m=re.findall(r'"Device Utilization %"=(\d+)',subprocess.run(['ioreg','-r','-d','1','-c','IOAccelerator'],capture_output=True,text=True).stdout); return max(map(int,m)) if m else 100
def stopped(pid): return 'T' in subprocess.run(['ps','-o','stat=','-p',str(pid)],capture_output=True,text=True).stdout
P=subprocess.Popen(['/Applications/Blender.app/Contents/MacOS/Blender','-b','--factory-startup']+a); idle=0; c0=cpu(P.pid)
while P.poll() is None:                        # watchdog: hung = CPU and GPU both idle for 4 minutes (a GPU render keeps the GPU busy; a paused job doesn't count)
    try: P.wait(15); break
    except subprocess.TimeoutExpired: pass
    c=cpu(P.pid); idle=idle+1 if c-c0<.3 and gpu()<8 and not stopped(P.pid) else 0; c0=c
    if idle>=16: print('bl.py: HUNG for 4 minutes (CPU and GPU idle), stopped it so the slot is free. Submit again; use fewer frames.',flush=True); P.kill(); P.wait(); sys.exit(75)
sys.exit(P.returncode)
