"""Run drawing jobs on a few persistent worker processes."""

from __future__ import annotations

import contextlib
import json
import os
import queue
import signal
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import nb3_motion
import nb3_shots


def stop(proc):
    """End a worker together with the ffmpeg it may be reading from."""
    if hasattr(os, "killpg"):
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)
    proc.kill()


def run(jobs, count):
    """Yield (job, answer) as jobs finish. With one worker everything runs in this process.

    Workers are plain subprocesses, each leading its own process group. They end the
    group when their input closes, so a killed film command leaves none of them
    running and callers need no `__main__` guard.
    """
    count = min(count, len(jobs))
    if count <= 1:
        memo = {}
        try:
            for job in jobs:
                yield job, nb3_shots.answer(job, memo)
        finally:
            nb3_motion.picture.cache_clear()
        return
    crew = [
        subprocess.Popen([sys.executable, nb3_shots.__file__], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, encoding="utf8", start_new_session=True)
        for _ in range(count)
    ]
    idle = queue.SimpleQueue()
    for proc in crew:
        idle.put(proc)

    def ask(job):
        proc = idle.get()
        try:
            proc.stdin.write(json.dumps(job) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
        except OSError:
            line = ""
        finally:
            idle.put(proc)
        return job, json.loads(line) if line else {"error": "a drawing process stopped unexpectedly"}

    pool = ThreadPoolExecutor(count)
    tasks = [pool.submit(ask, job) for job in jobs]
    try:
        for task in as_completed(tasks):
            yield task.result()
    finally:
        for task in tasks:
            task.cancel()
        for proc in crew:
            stop(proc)
        pool.shutdown()
        for proc in crew:
            for pipe in (proc.stdin, proc.stdout):
                with contextlib.suppress(OSError):
                    pipe.close()
            proc.wait()
