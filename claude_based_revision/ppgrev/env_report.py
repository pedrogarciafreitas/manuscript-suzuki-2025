"""Hardware / software report for Appendix A (Table app_training)."""
from __future__ import annotations

import json
import os
import platform
import subprocess


def _cpu_name():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


def _os_name():
    try:
        with open("/etc/os-release") as f:
            d = dict(l.strip().split("=", 1) for l in f if "=" in l)
        return d.get("PRETTY_NAME", "").strip('"') + f" (kernel {platform.release()})"
    except Exception:
        return platform.platform()


def collect():
    info = dict(cpu=_cpu_name(), cpu_logical_cores=os.cpu_count(), os=_os_name(),
                python=platform.python_version())
    try:
        import psutil
        info["ram_gb"] = round(psutil.virtual_memory().total / 2 ** 30, 1)
    except Exception:
        info["ram_gb"] = None
    for mod, name in [("torch", "PyTorch"), ("torchvision", "torchvision"), ("pyts", "pyts"),
                      ("aeon", "aeon"), ("imblearn", "imbalanced-learn"), ("optuna", "Optuna"),
                      ("sklearn", "scikit-learn"), ("numpy", "NumPy")]:
        try:
            info[name] = __import__(mod).__version__
        except Exception:
            info[name] = None
    try:
        import pyts.image as pi
        info["pyts_mtf_default_n_bins"] = pi.MarkovTransitionField().get_params()["n_bins"]
        info["pyts_rp_defaults"] = pi.RecurrencePlot().get_params()
    except Exception:
        pass
    try:
        import torch
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["cuda_runtime"] = torch.version.cuda
            info["cudnn"] = torch.backends.cudnn.version()
    except Exception:
        pass
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=20)
        if out.returncode == 0:
            info["nvidia_smi"] = out.stdout.strip()
    except Exception:
        pass
    return info


def write(results_dir):
    info = collect()
    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, "env.json")
    with open(path, "w") as f:
        json.dump(info, f, indent=1)
    print(json.dumps(info, indent=1))
    print("written to", path)
    return info
