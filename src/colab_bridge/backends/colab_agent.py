"""The program that runs on the Colab VM, as one detached job (docs/SPIKE_RESULTS.md, run 4).

One job, so one kernel: it installs Ollama if needed, then supervises ``ollama serve`` for the
life of the runtime. Its cell stays busy, which is what keeps Colab from reclaiming the VM as idle.
The dead-man's switch runs in its own thread from the first second, before the install, and the
agent never exits on its own: if the install or Ollama fails it keeps the switch running, so a VM
the desktop lost track of still deletes itself. Every few seconds it:

* restarts ``ollama serve`` if it exited;
* writes ``metrics.json`` (GPU memory and use, RAM, loaded models) for the desktop's heartbeat;
* checks the dead-man's switch: the desktop rewrites ``heartbeat.json`` every 15 s, and if the file
  is older than ``deadman_seconds`` the VM deletes its own runtime through the Colab API, using the
  colaboratory-only token in that file (spike S7: gone 47 s after the last heartbeat). With a limit
  longer than the token's remaining life (over ~25 min) it acts two minutes before the token
  expires instead, so the switch always works.

It prints progress lines starting with ``AGENT`` to its log; the desktop follows the log over HTTP.
The token is never printed.
"""

from __future__ import annotations

REMOTE_DIR = "/content/gc_labs"

AGENT = r'''
import json, os, shutil, subprocess, threading, time, urllib.request

BASE = "/content/gc_labs"
cfg = json.load(open(BASE + "/config.json"))
ENV = dict(os.environ, **cfg.get("env", {}))

def say(msg):
    print("AGENT " + msg, flush=True)

def sh(cmd, timeout):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        print(f"timed out after {timeout} s: {cmd[:80]}", flush=True)
        return 124
    if r.returncode:
        print((r.stdout + r.stderr)[-1500:], flush=True)
    return r.returncode

# ---- dead-man's switch (armed first, in its own thread)
def delete_self(hb):
    url = "https://colaboratory.googleapis.com/v1beta/" + hb["runtime_name"] + "?allowMissing=true"
    headers = {"Authorization": "Bearer " + hb["token"]}
    if hb.get("quota_project"):
        headers["X-Goog-User-Project"] = hb["quota_project"]
    try:
        r = urllib.request.urlopen(urllib.request.Request(url, method="DELETE", headers=headers), timeout=30)
        say(f"deadman DELETE status={r.status}")
        return True
    except Exception as e:
        say(f"deadman DELETE failed {type(e).__name__} {getattr(e, 'code', '')}")
        return False

def deadman():
    last_attempt = 0.0
    while True:
        time.sleep(5)
        now = time.time()
        try:
            hb_path = BASE + "/heartbeat.json"
            hb = json.load(open(hb_path))
            age = now - os.path.getmtime(hb_path)
        except Exception:
            continue
        limit = hb.get("deadman_seconds") or 0
        # The token in the file is the only way to delete ourselves; with a long limit it would expire
        # first. So act a little before it does, but never within 3 minutes of the last heartbeat.
        # Counted from when the file was written, on this VM's clock (the PC's clock may be off).
        if hb.get("token_expires_in") is not None:
            left = hb["token_expires_in"]
        else:
            left = (hb.get("token_expires_at") or 0) - os.path.getmtime(hb_path)
        if limit and left > 0:
            limit = min(limit, max(180, left - 120))
        if limit and age > limit and now - last_attempt > 60:
            last_attempt = now
            say(f"deadman: no heartbeat for {age:.0f} s (limit {limit} s)")
            delete_self(hb)

threading.Thread(target=deadman, name="deadman", daemon=True).start()

def hold(msg):
    # Never exit: the switch thread lives only as long as this process does.
    say("FAILED " + msg)
    while True:
        time.sleep(3600)

# ---- install (skipped when this VM already has Ollama, e.g. after a reconnect)
t0 = time.time()
if shutil.which("ollama") is None:
    say("installing")
    sh("apt-get -qq update >/dev/null 2>&1; DEBIAN_FRONTEND=noninteractive apt-get -qq install -y zstd >/dev/null 2>&1",
       timeout=300)
    rc = sh("curl -fsSL --connect-timeout 30 --max-time 120 https://ollama.com/install.sh -o /tmp/ollama-install.sh"
            " && sh /tmp/ollama-install.sh", timeout=900)
    if rc or shutil.which("ollama") is None:
        hold(f"install rc={rc}")
say(f"installed seconds={time.time() - t0:.1f}")

# ---- serve
def start():
    log = open(BASE + "/ollama.log", "ab")
    return subprocess.Popen(["ollama", "serve"], env=ENV, stdout=log, stderr=subprocess.STDOUT)

def get(path, timeout=3):
    return json.loads(urllib.request.urlopen("http://127.0.0.1:11434" + path, timeout=timeout).read())

proc = start()
for _ in range(60):
    try:
        say("READY version=" + get("/api/version")["version"])
        break
    except Exception:
        time.sleep(1)
else:
    hold("serve: ollama did not answer within 60 s")

# ---- metrics
def metrics():
    m = {"at": time.time()}
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
        name, used, total, util = [x.strip() for x in out.strip().splitlines()[0].split(",")]
        m.update(gpu_name=name, vram_used_mib=float(used), vram_total_mib=float(total), gpu_util_pct=float(util))
    except Exception as e:
        m["gpu_error"] = repr(e)[:200]
    try:
        mem = dict(l.split(":", 1) for l in open("/proc/meminfo").read().splitlines() if ":" in l)
        total = int(mem["MemTotal"].split()[0]) * 1024 / 1e9  # /proc/meminfo's "kB" are KiB; shown in GB
        avail = int(mem["MemAvailable"].split()[0]) * 1024 / 1e9
        m.update(ram_total_gb=round(total, 1), ram_used_gb=round(total - avail, 1))
    except Exception:
        pass
    try:
        m["loaded"] = [x["name"] for x in get("/api/ps").get("models", [])]
    except Exception:
        m["loaded"] = []
    tmp = BASE + "/metrics.tmp"
    with open(tmp, "w") as f:
        json.dump(m, f)
    os.replace(tmp, BASE + "/metrics.json")

# ---- supervise
last_metrics = 0.0
while True:  # metrics first, so the desktop gets the GPU's name and memory right after READY
    if proc.poll() is not None:
        say(f"ollama exited rc={proc.returncode}; restarting")
        proc = start()
    now = time.time()
    if now - last_metrics >= 10:
        last_metrics = now
        try:
            metrics()
        except Exception as e:
            say(f"metrics failed {e!r}"[:200])
    time.sleep(5)
'''
