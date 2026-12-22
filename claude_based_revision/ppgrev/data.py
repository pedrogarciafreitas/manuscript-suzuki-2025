"""BUT PPG (v1.0.0, 48 recordings / 12 subjects) loading.

The WFDB reader is a verbatim copy of ``src/util/wfdb/_wfdb.py`` of the original
repository, so that the signals fed to the projections are bit-identical to the
ones used in the original experiments.  Records are listed from ``RECORDS``
(entries ending in ``PPG``), as in ``src/dataset/_butppg.py``; labels come from
``quality-hr-ann.csv`` (1 = good/high quality = positive class).

Subject = first three digits of the six-digit record ID; measurement = last three
digits.  Measurements 001-003 were recorded at rest (sitting) and 004 while
walking (Nemcova et al., BioMed Res. Int. 2021), which defines the condition.
"""
from __future__ import annotations

import csv
import glob
import os
from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd

from .config import SIGNAL_LENGTH


# ----------------------------------------------------------------------------
# Verbatim copy of the original reader (src/util/wfdb/_wfdb.py)
# ----------------------------------------------------------------------------
class _Record:  # minimal stand-in for wfdb.Record (only attributes are used)
    pass


def read_wfdb_original(file_dir, file_name):
    record = _Record()
    _read_header(record, file_dir, file_name)
    record.p_signal = np.zeros(shape=(record.sig_len, record.n_sig))
    for signal_file_name in set(record.file_name):
        _read_signal(record, file_dir, signal_file_name)
    return record


def _read_header(record, file_dir, file_name):
    def read_channel(line, sig_index):
        if len(line) > 0 and not line.startswith('#'):
            signal = line
            record.file_name[sig_index], signal = signal.split(' ', maxsplit=1)
            record.fmt[sig_index], signal = signal.split(' ', maxsplit=1)
            record.adc_gain[sig_index], signal = signal.split('(', maxsplit=1)
            record.baseline[sig_index], signal = signal.split(')/', maxsplit=1)
            record.units[sig_index], signal = signal.split(' ', maxsplit=1)
            record.adc_gain[sig_index] = float(record.adc_gain[sig_index])
            record.baseline[sig_index] = int(record.baseline[sig_index])
            record.sig_name[sig_index] = None

    with open(os.path.join(file_dir, file_name + '.hea'), 'r', encoding="utf-8") as f:
        head = f.readline().split(' ')
        record.record_name = head[0]
        record.n_sig = int(head[1])
        record.fs = int(head[2])
        record.sig_len = int(head[3])
        for field in ['file_name', 'fmt', 'adc_gain', 'baseline', 'units', 'sig_name']:
            setattr(record, field, [None] * record.n_sig)
        for i, line in enumerate(f):
            read_channel(line, i)


def _read_signal(record, file_dir, signal_file_name):
    with open(os.path.join(file_dir, signal_file_name), 'rb') as f:
        for signal_index in range(record.n_sig):
            if (record.file_name[signal_index] == signal_file_name and
                    record.fmt[signal_index] in ['8', '16', '24', '32']):
                data_size = int(record.fmt[signal_index]) // 8
                for signal_sample in range(record.sig_len):
                    content = f.read(data_size)
                    digital_data = int(content.hex(), 16)
                    record.p_signal[signal_sample][signal_index] = (
                        (digital_data - record.baseline[signal_index]) / record.adc_gain[signal_index]
                    )


# ----------------------------------------------------------------------------
@dataclass
class ButPPG:
    """All 48 recordings, in a fixed order (sorted by record ID)."""
    table: pd.DataFrame          # one row per recording
    X: np.ndarray                # (48, 300) float64 raw PPG
    y: np.ndarray                # (48,) int64, 1 = good

    @property
    def subjects(self) -> List[str]:
        return sorted(self.table["subject"].unique())

    def indices_of(self, subjects) -> np.ndarray:
        return np.flatnonzero(self.table["subject"].isin(list(subjects)).to_numpy())


def _read_csv(path):
    with open(path, "r", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _list_ppg_records(root):
    rec_file = os.path.join(root, "RECORDS")
    if os.path.exists(rec_file):
        with open(rec_file) as f:
            recs = [l.strip() for l in f if l.strip()]
        recs = [r for r in recs if r.endswith("PPG")]
        if recs:
            return recs
    # fallback: scan the folder structure  <id>/<id>_PPG.hea
    hea = sorted(glob.glob(os.path.join(root, "*", "*_PPG.hea")))
    return [os.path.relpath(h, root)[:-4] for h in hea]


def load_butppg(root: str, reader: str = "original") -> ButPPG:
    """reader: 'original' (verbatim copy of the repository reader, default) or 'wfdb' (wfdb.rdrecord)."""
    if not os.path.isdir(root):
        raise FileNotFoundError(
            f"BUT PPG folder not found: {root!r}. Download BUT PPG v1.0.0 from PhysioNet "
            "(https://physionet.org/content/butppg/1.0.0/) and pass --data-root.")
    ann = {int(r["ID"]): r for r in _read_csv(os.path.join(root, "quality-hr-ann.csv"))}
    info_path = os.path.join(root, "subject-info.csv")
    info = {int(r["ID"]): r for r in _read_csv(info_path)} if os.path.exists(info_path) else {}

    rows, signals = [], []
    for rec in _list_ppg_records(root):
        base = os.path.basename(rec)
        rid = int(base.removesuffix("_PPG"))
        file_dir, file_name = os.path.split(os.path.join(root, rec))
        if reader == "wfdb":
            import wfdb
            r = wfdb.rdrecord(os.path.join(file_dir, file_name))
        else:
            r = read_wfdb_original(file_dir, file_name)
        sig = np.asarray(r.p_signal, dtype=np.float64).reshape(-1)
        if sig.size != SIGNAL_LENGTH:
            raise ValueError(f"record {rec}: expected {SIGNAL_LENGTH} samples, got {sig.size}")
        sid = f"{rid:06d}"
        meas = int(sid[3:])
        motion = None
        if rid in info:
            for k, v in info[rid].items():
                if k and k.strip().lower().startswith("motion"):
                    motion = v
        rows.append(dict(
            record_id=sid, record_path=rec, subject_code=sid[:3], measurement=meas,
            condition="walking" if meas == 4 else "static",
            label=int(ann[rid]["Quality"]), hr=float(ann[rid].get("HR", "nan") or "nan"),
            fs=r.fs, motion_info=motion,
        ))
        signals.append(sig)

    order = np.argsort([r["record_id"] for r in rows], kind="stable")
    rows = [rows[i] for i in order]
    X = np.stack([signals[i] for i in order])
    table = pd.DataFrame(rows)
    codes = sorted(table["subject_code"].unique())
    table["subject"] = table["subject_code"].map({c: f"S{i + 1:02d}" for i, c in enumerate(codes)})
    y = table["label"].to_numpy().astype(np.int64)
    return ButPPG(table=table, X=X, y=y)


def describe(ds: ButPPG) -> str:
    t = ds.table
    lines = [f"recordings: {len(t)}   subjects: {t['subject'].nunique()}   "
             f"good: {int((t.label == 1).sum())}   bad: {int((t.label == 0).sum())}"]
    ct = pd.crosstab(t["condition"], t["label"].map({0: "bad", 1: "good"}))
    lines.append("condition x label:\n" + ct.to_string())
    per = t.groupby("subject").agg(code=("subject_code", "first"), n=("label", "size"),
                                   bad=("label", lambda s: int((s == 0).sum())))
    lines.append("per subject:\n" + per.to_string())
    return "\n".join(lines)
