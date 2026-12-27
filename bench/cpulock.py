"""CPU lock with a gate, so that waiting exclusive jobs are not starved, and a check for other load during a run.

Order: take the gate, then the lock, then release the gate. New jobs queue at the gate behind a waiting speed run.
"""
import contextlib, fcntl, os, resource, subprocess, time

HZ = os.sysconf("SC_CLK_TCK")


@contextlib.contextmanager
def hold(lock, exclusive):
    with open(os.path.join(os.path.dirname(lock), "cpu.gate"), "a") as g, open(lock) as f:
        fcntl.flock(g, fcntl.LOCK_EX)
        fcntl.flock(f, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        fcntl.flock(g, fcntl.LOCK_UN)
        yield


def busy():
    v = list(map(int, open("/proc/stat").readline().split()[1:9]))
    return (sum(v) - v[3] - v[4]) / HZ


def own():
    t = 0.0
    for w in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN):
        r = resource.getrusage(w)
        t += r.ru_utime + r.ru_stime
    return t


def settle(limit=0.5, tries=40):
    """Wait until the machine is nearly idle. Returns the busy cores seen last."""
    c = 99.0
    for _ in range(tries):
        b, t = busy(), time.time()
        time.sleep(0.5)
        c = (busy() - b) / (time.time() - t)
        if c <= limit:
            break
    return c


class Others:
    """Average number of cores used by other processes between start and stop."""
    def __enter__(self):
        self.b, self.o, self.t = busy(), own(), time.time()
        return self

    def __exit__(self, *a):
        self.cores = max(0.0, (busy() - self.b - (own() - self.o)) / (time.time() - self.t))


class Turn:
    """Exclusive lock kept for several short runs, at most about `piece` seconds plus one run, then given up so that others get their turn."""
    def __init__(self, lock, piece=170):
        self.lock, self.piece, self.cm, self.t = lock, piece, None, 0

    def release(self):
        if self.cm:
            self.cm.__exit__(None, None, None)
            self.cm = None

    def ready(self):
        if self.cm and time.time() - self.t > self.piece:
            self.release()
            time.sleep(1)
        if not self.cm:
            self.cm = hold(self.lock, True)
            self.cm.__enter__()
            self.t = time.time()


def exclusive_run(turn, cmd, limit=0.6, tries=5):
    """Runs cmd alone. A run that overlapped with other load is thrown away and repeated."""
    for k in range(tries):
        turn.ready()
        before = settle()
        with Others() as o:
            p = subprocess.run(list(map(str, cmd)), capture_output=True, text=True)
        if p.returncode or (o.cores <= limit and before <= limit):
            break
        print(f"  overlap: {before:.1f} cores busy before, {o.cores:.1f} cores used by others; run discarded", flush=True)
        if k >= 1:
            turn.release()
            time.sleep(5)
    return p, o.cores, before, k, o.cores <= limit and before <= limit
