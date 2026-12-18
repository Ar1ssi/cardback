"""Start ComfyUI (the AMD portable build) so it cannot take the PC's RAM:
- its working set (the RAM it holds) is capped hard at --ws GB: copying a model file to the GPU reads it through RAM,
  and without the cap Windows keeps every page read until RAM runs out, then pages the other apps out with it; with
  it, Windows drops ComfyUI's own oldest pages (a model file's pages go back to the standby cache) and no one else's;
- it is watched, and killed if the PC's free RAM stays under --floor GB for GRACE s;
- it runs inside a Windows job object whose committed memory is capped (--limit GB: past it ComfyUI's allocations
  fail rather than page the PC to a stop). Only a backstop: safetensors maps a model file copy-on-write, which commits
  the whole file (9.4 GB for the fp8 Qwen text encoder, 20.4 GB for its edit model; GGUF is mapped read-only).
Started with --disable-pinned-memory (pinned RAM cannot be paged out) and --cache-none (nothing kept between nodes or
runs, so a model is let go once its nodes are done). Closing this launcher (Ctrl+C) closes ComfyUI too.

  python start-comfy.py [--ws 10] [--limit 40] [--floor 3] [--log comfy.log] [-- extra ComfyUI args]

Stdlib only; any Python 3 on Windows."""
import argparse
import ctypes
import os
import subprocess
import sys
import time
from ctypes import wintypes

ROOT = os.environ.get("COMFY_ROOT", r"E:\tools\ComfyUI_windows_portable")
FLAGS = ["--windows-standalone-build", "--disable-pinned-memory", "--cache-none"]
GB = 1024 ** 3
GRACE = 2              # s free RAM may stay under --floor before ComfyUI is killed

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
ntdll = ctypes.WinDLL("ntdll")


class IO_COUNTERS(ctypes.Structure):
    _fields_ = [(n, ctypes.c_ulonglong) for n in ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                                                  "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]


class BASIC_LIMIT(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong),
                ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]


class EXTENDED_LIMIT(ctypes.Structure):
    _fields_ = [("BasicLimitInformation", BASIC_LIMIT), ("IoInfo", IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]


class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD)] + \
               [(n, ctypes.c_ulonglong) for n in ("ullTotalPhys", "ullAvailPhys", "ullTotalPageFile",
                                                  "ullAvailPageFile", "ullTotalVirtual", "ullAvailVirtual",
                                                  "ullAvailExtendedVirtual")]


class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + \
               [(n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                               "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                                               "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage",
                                               "PrivateUsage")]


JobObjectExtendedLimitInformation = 9
QUOTA_LIMITS_HARDWS_MIN_DISABLE = 0x2
QUOTA_LIMITS_HARDWS_MAX_ENABLE = 0x4
JOB_OBJECT_LIMIT_JOB_MEMORY = 0x200
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
CREATE_SUSPENDED = 0x4

k32.CreateJobObjectW.restype = wintypes.HANDLE
k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
k32.QueryInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
                                          ctypes.c_void_p]
k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
k32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
k32.SetProcessWorkingSetSizeEx.argtypes = [wintypes.HANDLE, ctypes.c_size_t, ctypes.c_size_t, wintypes.DWORD]
k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
ntdll.NtResumeProcess.argtypes = [wintypes.HANDLE]


def check(ok, what):
    if not ok:
        raise OSError(ctypes.get_last_error(), f"{what} failed")


def capped_job(limit_bytes):
    job = k32.CreateJobObjectW(None, None)
    check(job, "CreateJobObject")
    info = EXTENDED_LIMIT()
    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_JOB_MEMORY | JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    info.JobMemoryLimit = limit_bytes
    check(k32.SetInformationJobObject(job, JobObjectExtendedLimitInformation, ctypes.byref(info),
                                      ctypes.sizeof(info)), "SetInformationJobObject")
    return job


def peak_job(job):
    info = EXTENDED_LIMIT()
    check(k32.QueryInformationJobObject(job, JobObjectExtendedLimitInformation, ctypes.byref(info),
                                        ctypes.sizeof(info), None), "QueryInformationJobObject")
    return info.PeakJobMemoryUsed


def cap_working_set(handle, max_bytes):
    """Hard upper bound on the process's working set (soft lower bound: Windows may trim it to nothing)."""
    check(k32.SetProcessWorkingSetSizeEx(handle, 256 * 1024 ** 2, max_bytes,
                                         QUOTA_LIMITS_HARDWS_MIN_DISABLE | QUOTA_LIMITS_HARDWS_MAX_ENABLE),
          "SetProcessWorkingSetSizeEx")


def held(handle):
    """(working set, private bytes) of the process."""
    c = PROCESS_MEMORY_COUNTERS_EX()
    c.cb = ctypes.sizeof(c)
    if not k32.K32GetProcessMemoryInfo(handle, ctypes.byref(c), c.cb):
        return 0, 0
    return c.WorkingSetSize, c.PrivateUsage


def free_ram():
    st = MEMORYSTATUSEX()
    st.dwLength = ctypes.sizeof(st)
    check(k32.GlobalMemoryStatusEx(ctypes.byref(st)), "GlobalMemoryStatusEx")
    return st.ullAvailPhys


def say(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ws", type=float, default=10.0, help="GB of RAM ComfyUI may hold at once (10)")
    ap.add_argument("--limit", type=float, default=40.0, help="GB of committed memory ComfyUI may use (40)")
    ap.add_argument("--floor", type=float, default=3.0, help="GB of free RAM below which ComfyUI is killed (3)")
    ap.add_argument("--log", default="comfy.log", help="ComfyUI's own output (comfy.log)")
    ap.add_argument("extra", nargs="*", help="more ComfyUI arguments (after --)")
    a = ap.parse_args(argv)

    job = capped_job(int(a.limit * GB))
    cmd = [os.path.join(ROOT, "python_embeded", "python.exe"), "-s", os.path.join("ComfyUI", "main.py")] + FLAGS + a.extra
    log = open(a.log, "ab")
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, creationflags=CREATE_SUSPENDED)
    handle = int(proc._handle)
    try:
        check(k32.AssignProcessToJobObject(job, handle), "AssignProcessToJobObject")
        cap_working_set(handle, int(a.ws * GB))
    except OSError:
        proc.kill()
        raise
    ntdll.NtResumeProcess(handle)
    say(f"ComfyUI pid {proc.pid}: holds at most {a.ws:g} GB RAM, {a.limit:g} GB committed, killed under {a.floor:g} GB "
        f"free RAM; log {os.path.abspath(a.log)}")

    low_since, shown, lowest, last = None, 0, free_ram(), 0
    try:
        while proc.poll() is None:
            time.sleep(0.5)
            free, peak = free_ram(), peak_job(job)
            if peak - shown >= GB / 2 or free <= lowest - GB or time.time() - last >= 30:
                shown, lowest, last = max(shown, peak), min(lowest, free), time.time()
                ws, private = held(handle)
                say(f"ComfyUI holds {ws / GB:.1f} GB (private {private / GB:.1f}), peak {peak / GB:.1f} GB "
                    f"committed; {free / GB:.1f} GB free RAM")
            if free < a.floor * GB:
                low_since = low_since or time.time()
                if time.time() - low_since >= GRACE:
                    say(f"free RAM {free / GB:.1f} GB under {a.floor:g} GB for {GRACE:g} s: killing ComfyUI "
                        f"(peak {peak / GB:.1f} GB)")
                    k32.TerminateJobObject(job, 1)
                    proc.wait()
                    return 3
            else:
                low_since = None
    except KeyboardInterrupt:
        say("stopping ComfyUI")
        k32.TerminateJobObject(job, 1)
        proc.wait()
        return 130
    say(f"ComfyUI exited {proc.returncode} (peak {peak_job(job) / GB:.1f} GB committed)")
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
