#!/usr/bin/env python3
"""Audit side of the sycl-agent evidence model: manifest, verify, AUDIT.md, DIAGNOSIS.md.

Called through `.sycl/scripts/evidence.sh {manifest,verify,audit,diagnosis,list}`.

The capture side (evidence.sh) answers "what happened". This answers the reviewer's question:
"is every number in the report backed by something a machine produced, and can I still check it?"
A claim in state with no run record behind it is reported as UNBACKED — the audit never has to
decide whether to trust the agent, only whether the evidence exists and still hashes.

See .sycl/references/evidence-model.md.
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import hashlib
import json
import os
import re
import sys

# ---------------------------------------------------------------------------- io helpers ---------


def utcnow() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_json(path):
    try:
        with open(path) as fh:
            return json.load(fh)
    except Exception:
        return None


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


class Ctx:
    """Everything the audit reads, loaded once."""

    def __init__(self, sycl_dir: str):
        self.sycl = os.path.abspath(sycl_dir)
        self.state = os.path.join(self.sycl, "state")
        self.reports = os.path.join(self.sycl, "reports")
        self.evid = os.path.join(self.reports, "evidence")

        self.project = load_json(os.path.join(self.state, "project.json")) or {}
        self.index = load_json(os.path.join(self.state, "kernels", "index.json")) or {}
        self.kernels = {}
        kdir = os.path.join(self.state, "kernels")
        if os.path.isdir(kdir):
            for fn in sorted(os.listdir(kdir)):
                if fn.endswith(".json") and fn != "index.json":
                    d = load_json(os.path.join(kdir, fn))
                    if isinstance(d, dict):
                        self.kernels[d.get("id") or fn[:-5]] = d
        self.optim = {}
        odir = os.path.join(self.state, "optimization")
        if os.path.isdir(odir):
            for fn in sorted(os.listdir(odir)):
                if fn.endswith(".json"):
                    d = load_json(os.path.join(odir, fn))
                    if isinstance(d, dict):
                        self.optim[d.get("kernel_id") or fn[:-5]] = d
        self.e2e_baseline = load_json(os.path.join(self.state, "profile", "e2e.baseline.json"))
        self.e2e_final = load_json(os.path.join(self.state, "profile", "e2e.final.json"))

        self.records = self._load_records()
        self.by_id = {r["run_id"]: r for r in self.records if r.get("run_id")}
        self.envs = {}
        edir = os.path.join(self.evid, "env")
        if os.path.isdir(edir):
            for fn in sorted(os.listdir(edir)):
                if fn.endswith(".json"):
                    d = load_json(os.path.join(edir, fn))
                    if isinstance(d, dict):
                        self.envs[d.get("id") or fn[:-5]] = d

    def _load_records(self):
        out = []
        if not os.path.isdir(self.evid):
            return out
        for cls in sorted(os.listdir(self.evid)):
            cdir = os.path.join(self.evid, cls)
            if cls == "env" or not os.path.isdir(cdir):
                continue
            for subj in sorted(os.listdir(cdir)):
                sdir = os.path.join(cdir, subj)
                if not os.path.isdir(sdir):
                    continue
                for fn in sorted(os.listdir(sdir)):
                    if not fn.endswith(".json"):
                        continue
                    d = load_json(os.path.join(sdir, fn))
                    if isinstance(d, dict) and d.get("schema") == "sycl-agent/run-record":
                        d["_path"] = os.path.join(sdir, fn)
                        out.append(d)
        out.sort(key=lambda r: r.get("ts", ""))
        return out

    # -- lookups ----------------------------------------------------------------------------------
    def records_for(self, cls=None, subject=None, label=None):
        res = self.records
        if cls:
            res = [r for r in res if r.get("class") == cls]
        if subject:
            res = [r for r in res if r.get("subject") == subject]
        if label:
            res = [r for r in res if (r.get("label") or "") == label]
        return res

    def resolve(self, ref):
        """Resolve an evidence pointer: a run id, a list of them, or a record path."""
        if not ref:
            return []
        if isinstance(ref, str):
            ref = [ref]
        out = []
        for item in ref:
            if not isinstance(item, str):
                continue
            rec = self.by_id.get(item)
            if rec is None and item.endswith(".json"):
                rec = self.by_id.get(os.path.basename(item)[:-5])
            if rec:
                out.append(rec)
        return out

    def rel(self, path):
        return os.path.relpath(path, self.reports).replace(os.sep, "/")


# ---------------------------------------------------------------------------- manifest -----------

KIND_BY_EXT = {
    ".log": "log", ".json": "json", ".csv": "csv", ".asm": "asm", ".ip": "asm",
    ".stall": "asm", ".pdf": "pdf", ".md": "md", ".txt": "text", ".png": "image",
}


def cmd_manifest(ctx: Ctx, args) -> int:
    """Hash every artifact under reports/ so a later edit or a lost sync is detectable."""
    arts, total, by_class = [], 0, {}
    if os.path.isdir(ctx.reports):
        for root, dirs, files in os.walk(ctx.reports):
            dirs[:] = [d for d in dirs if d not in (".pull-backups", "__pycache__")]
            for fn in sorted(files):
                full = os.path.join(root, fn)
                if os.path.islink(full) or fn == "manifest.json":
                    continue
                try:
                    size = os.path.getsize(full)
                    entry = {
                        "path": ctx.rel(full),
                        "sha256": sha256_file(full),
                        "bytes": size,
                        "kind": KIND_BY_EXT.get(os.path.splitext(fn)[1].lower(), "other"),
                        "mtime": _dt.datetime.fromtimestamp(
                            os.path.getmtime(full), _dt.timezone.utc
                        ).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    }
                except OSError:
                    continue
                total += size
                arts.append(entry)

    stem_to_rec = {}
    for r in ctx.records:
        stem_to_rec[os.path.splitext(ctx.rel(r["_path"]))[0]] = r
        by_class[r.get("class", "?")] = by_class.get(r.get("class", "?"), 0) + 1
    for a in arts:
        rec = stem_to_rec.get(os.path.splitext(a["path"])[0])
        if rec:
            a["run_id"] = rec.get("run_id")
            a["class"] = rec.get("class")
            a["subject"] = rec.get("subject")
            if a["kind"] == "json":
                a["kind"] = "record"

    manifest = {
        "schema": "sycl-agent/evidence-manifest",
        "project": ctx.project.get("name", ""),
        "totals": {
            "records": len(ctx.records),
            "artifacts": len(arts),
            "bytes": total,
            "by_class": by_class,
        },
        "env_fingerprints": [
            {
                "id": e.get("id"),
                "path": f"evidence/env/{e.get('id')}.json",
                "gpu": e.get("gpu"),
                "freq_pinned": e.get("freq_pinned"),
                "used_by": sum(1 for r in ctx.records if r.get("env_fingerprint") == e.get("id")),
            }
            for e in ctx.envs.values()
        ],
        "artifacts": arts,
        "updated_at": utcnow(),
    }
    os.makedirs(ctx.evid, exist_ok=True)
    out = os.path.join(ctx.evid, "manifest.json")
    with open(out, "w") as fh:
        json.dump(manifest, fh, indent=2)
        fh.write("\n")
    print(
        f"manifest: {len(arts)} artifacts, {len(ctx.records)} records, "
        f"{total/1e6:.1f} MB -> {ctx.rel(out)}"
    )
    return 0


# ---------------------------------------------------------------------------- verify -------------

class Finding:
    __slots__ = ("check", "severity", "subject", "message")

    def __init__(self, check, severity, subject, message):
        self.check, self.severity, self.subject, self.message = check, severity, subject, message


def _kernel_active(k):
    return k.get("status") not in ("skipped", "needs-reference")


def collect_findings(ctx: Ctx):
    """The mechanical audit. Each finding names a claim that evidence does not (yet) support."""
    f = []
    manifest = load_json(os.path.join(ctx.evid, "manifest.json")) or {}
    man_by_path = {a["path"]: a for a in manifest.get("artifacts", [])}

    # E1 — a passing unit test must be backed by a record whose PROCESS exited 0.
    for kid, k in ctx.kernels.items():
        ut = k.get("unit_test") or {}
        if ut.get("result") == "pass":
            recs = ctx.resolve(ut.get("evidence")) or ctx.records_for("test", kid)
            if not recs:
                f.append(Finding("E1", "fail", kid, "unit_test.result=pass with no test run record"))
            else:
                latest = recs[-1]
                if latest.get("exit_code") != 0:
                    f.append(Finding("E1", "fail", kid,
                                     f"claims pass but record {latest['run_id']} exited "
                                     f"{latest.get('exit_code')}"))
                # E11 — a pass that only just cleared the tolerance deserves a human's eyes.
                m = latest.get("measurements") or {}
                err, tol = fnum(m.get("max_abs_err")), fnum((m.get("tolerance") or {}).get("atol"))
                if err is not None and tol and tol > 0 and err > 0.9 * tol:
                    f.append(Finding("E11", "warn", kid,
                                     f"margin-thin: max_abs_err {err:g} vs atol {tol:g}"))
                if not (m.get("tolerance") and m.get("reference")):
                    f.append(Finding("E1b", "warn", kid,
                                     "test record lacks tolerance and/or reference description"))
        elif ut.get("result") == "fail":
            f.append(Finding("E1c", "warn", kid, "unit_test.result=fail is still recorded"))

    # E2 — every performance figure must come from a benchmark someone can re-run.
    for kid, k in ctx.kernels.items():
        if not _kernel_active(k):
            continue
        perf = k.get("performance") or {}
        ev = perf.get("evidence") or {}
        for slot in ("baseline", "optimized"):
            if not perf.get(slot):
                continue
            recs = ctx.resolve(ev.get(slot)) or ctx.records_for("bench", kid, label=slot)
            if not recs:
                f.append(Finding("E2", "fail", kid,
                                 f"performance.{slot}={perf[slot]!r} with no bench run record"))
            else:
                r = recs[-1]
                envid = r.get("env_fingerprint")
                envd = ctx.envs.get(envid) or {}
                if envd.get("freq_pinned") is not True:
                    f.append(Finding("E9", "warn", kid,
                                     f"unstable: {slot} bench {r['run_id']} ran with "
                                     f"freq_pinned={envd.get('freq_pinned')!r}"))
                if r.get("dirty"):
                    f.append(Finding("E10", "warn", kid,
                                     f"unreproducible: {slot} bench {r['run_id']} captured on a dirty tree"))
        # E7 — a speedup is only a speedup if both ends ran on the same machine, in the same state.
        b = ctx.resolve(ev.get("baseline")) or ctx.records_for("bench", kid, label="baseline")
        o = ctx.resolve(ev.get("optimized")) or ctx.records_for("bench", kid, label="final")
        if b and o and b[-1].get("env_fingerprint") != o[-1].get("env_fingerprint"):
            f.append(Finding("E7", "fail", kid,
                             "baseline and optimized benchmarks ran on different env fingerprints "
                             f"({b[-1].get('env_fingerprint')} vs {o[-1].get('env_fingerprint')})"))

    # E3 — a KEPT optimization changed the shipped code: it needs both gates on record.
    for kid, o in ctx.optim.items():
        for t in o.get("trials") or []:
            if t.get("decision") != "keep":
                continue
            ev = t.get("evidence") or {}
            n = t.get("n")
            if not (ctx.resolve(ev.get("test")) or ctx.resolve(ev.get("correctness"))):
                f.append(Finding("E3", "fail", kid, f"kept trial #{n} has no correctness record"))
            if not ctx.resolve(ev.get("bench_after")):
                f.append(Finding("E3", "fail", kid, f"kept trial #{n} has no post-change bench record"))

    # E6/E12 — the before/after profile is what shows the optimization went the RIGHT way.
    for kid, o in ctx.optim.items():
        kept = [t for t in (o.get("trials") or []) if t.get("decision") == "keep"]
        if not kept:
            continue
        optdir = os.path.join(ctx.reports, f"opt_{kid}")
        for side in ("baseline", "final"):
            d = os.path.join(optdir, side)
            if not (os.path.isdir(d) and any(os.scandir(d))):
                f.append(Finding("E6", "fail", kid, f"missing deep-profile artifacts: opt_{kid}/{side}/"))
        diag = os.path.join(optdir, "DIAGNOSIS.md")
        if not os.path.exists(diag):
            f.append(Finding("E12", "warn", kid,
                             f"no opt_{kid}/DIAGNOSIS.md — the before/after claim check is missing"))
        else:
            txt = open(diag, errors="replace").read().lower()
            if "verdict: supported" not in txt:
                f.append(Finding("E12", "warn", kid,
                                 "DIAGNOSIS.md verdict is not 'supported' — the speedup is not "
                                 "explained by the diagnosed bottleneck"))

    # E4 — the headline end-to-end number needs its own record, per case.
    for label, snap in (("baseline", ctx.e2e_baseline), ("final", ctx.e2e_final)):
        if not snap:
            continue
        cases = snap.get("cases") or [{"name": label}]
        recs = ctx.resolve(snap.get("evidence")) or ctx.records_for("e2e", label)
        if not recs:
            f.append(Finding("E4", "fail", f"e2e/{label}",
                             f"profile/e2e.{label}.json has no e2e run record"))
        elif len(recs) < len(cases):
            f.append(Finding("E4", "warn", f"e2e/{label}",
                             f"{len(cases)} e2e case(s) but only {len(recs)} record(s)"))

    # E5 — evidence that no longer hashes is not evidence.
    for r in ctx.records:
        logrel = r.get("log")
        if not logrel:
            f.append(Finding("E5", "fail", r.get("subject", "?"), f"record {r['run_id']} has no log"))
            continue
        full = os.path.join(ctx.reports, logrel)
        if not os.path.exists(full):
            f.append(Finding("E5", "fail", r.get("subject", "?"),
                             f"log missing for {r['run_id']}: {logrel}"))
            continue
        want = r.get("log_sha256")
        if want:
            got = sha256_file(full)
            if got != want:
                f.append(Finding("E5", "fail", r.get("subject", "?"),
                                 f"log for {r['run_id']} was modified after capture (sha mismatch)"))
        man = man_by_path.get(logrel)
        if man and want and man.get("sha256") != want:
            f.append(Finding("E5", "fail", r.get("subject", "?"),
                             f"manifest hash disagrees with record for {r['run_id']}"))
        if not r.get("env_fingerprint"):
            f.append(Finding("E5b", "warn", r.get("subject", "?"),
                             f"record {r['run_id']} has no env fingerprint"))

    # E8 — every number the REPORT shows to a human must exist in some record.
    final_report = os.path.join(ctx.reports, "FINAL_REPORT.md")
    if os.path.exists(final_report):
        txt = open(final_report, errors="replace").read()
        cited = set(re.findall(r"\b([a-z0-9]+-[A-Za-z0-9_.-]+-\d{8}T\d{6}Z-[0-9a-f]{6})\b", txt))
        unknown = sorted(c for c in cited if c not in ctx.by_id)
        for c in unknown:
            f.append(Finding("E8", "fail", "FINAL_REPORT.md", f"cites unknown run id {c}"))
        if not cited:
            f.append(Finding("E8", "warn", "FINAL_REPORT.md",
                             "cites no run ids — numbers are not traceable to evidence"))
    return f


def cmd_verify(ctx: Ctx, args) -> int:
    findings = collect_findings(ctx)
    fails = [x for x in findings if x.severity == "fail"]
    warns = [x for x in findings if x.severity == "warn"]

    claims = backed = 0
    for kid, k in ctx.kernels.items():
        ut = k.get("unit_test") or {}
        if ut.get("result") in ("pass", "fail"):
            claims += 1
            if ctx.resolve(ut.get("evidence")) or ctx.records_for("test", kid):
                backed += 1
        perf = k.get("performance") or {}
        ev = perf.get("evidence") or {}
        for slot in ("baseline", "optimized"):
            if perf.get(slot):
                claims += 1
                if ctx.resolve(ev.get(slot)) or ctx.records_for("bench", kid, label=slot):
                    backed += 1

    print(f"evidence verify — {ctx.project.get('name','(project)')} @ {utcnow()}")
    print(f"  records: {len(ctx.records)}  env fingerprints: {len(ctx.envs)}  "
          f"kernels: {len(ctx.kernels)}")
    print(f"  claims:  {claims} total, {backed} backed, {claims-backed} unbacked")
    for x in fails:
        print(f"  FAIL [{x.check}] {x.subject}: {x.message}")
    for x in warns:
        print(f"  WARN [{x.check}] {x.subject}: {x.message}")
    if not findings:
        print("  OK — every claim is backed and every log hash verified.")
    print(f"  => {len(fails)} failure(s), {len(warns)} warning(s)")

    if fails:
        return 1
    if warns and getattr(args, "strict", False):
        return 1
    return 0


# ---------------------------------------------------------------------------- diagnosis ----------

# Signals worth putting in front of a reviewer, in the order a diagnosis reads them.
# Counter column names differ between tools and arches ("XVE Stall Send[%]", "SendStall",
# "XVE_STALL_SEND"), so each pattern is order-agnostic on the "<reason> stall" pair.
def _stall(reason):
    return rf"(?:xve[_ ]?)?(?:stall.*{reason}|{reason}.*stall)"


SIGNAL_PATTERNS = [
    ("EU active %", r"(?:xve|eu)[_ ]?active"),
    ("SendStall %", _stall("send")),
    ("SbidStall %", _stall("sbid")),
    ("PipeStall %", _stall("pipe")),
    ("DistStall %", _stall("dist")),
    ("SyncStall %", _stall("sync")),
    ("ControlStall %", _stall("control")),
    ("InstrFetchStall %", _stall("instr")),
    ("Occupancy %", r"occupancy"),
    ("GPU read BW (GB/s)", r"(?:gpu|memory).*read.*(?:bandwidth|bytes|gb/s)"),
    ("GPU write BW (GB/s)", r"(?:gpu|memory).*write.*(?:bandwidth|bytes|gb/s)"),
    ("L1 hit %", r"\bl1\b.*(?:hit|miss)"),
    ("L3 hit %", r"\b(?:l3|llc)\b.*(?:hit|miss)"),
]

# Which direction a fix for each dominant stall should push the metric it blamed.
BLAME_DIRECTION = {
    "sendstall": ("SendStall %", "down"),
    "sbidstall": ("SbidStall %", "down"),
    "pipestall": ("PipeStall %", "down"),
    "diststall": ("DistStall %", "down"),
    "syncstall": ("SyncStall %", "down"),
    "controlstall": ("ControlStall %", "down"),
    "instrfetchstall": ("InstrFetchStall %", "down"),
    "occupancy": ("Occupancy %", "up"),
}


def read_metric_csvs(d):
    """Average each numeric metric across kernel instances in every *_transposed.csv under d."""
    vals = {}
    if not os.path.isdir(d):
        return vals
    for root, _dirs, files in os.walk(d):
        for fn in files:
            if not fn.endswith(".csv"):
                continue
            path = os.path.join(root, fn)
            try:
                with open(path, newline="", errors="replace") as fh:
                    rows = list(csv.reader(fh))
            except OSError:
                continue
            if not rows:
                continue
            # Find the header row: the first row where >1 cell is a plausible column name.
            hdr_i = next((i for i, r in enumerate(rows[:8]) if len(r) > 1), 0)
            hdr = [c.strip() for c in rows[hdr_i]]
            acc = {}
            for r in rows[hdr_i + 1:]:
                for i, cell in enumerate(r[: len(hdr)]):
                    v = fnum(cell.strip().rstrip("%"))
                    if v is None:
                        continue
                    acc.setdefault(hdr[i], []).append(v)
            for name, xs in acc.items():
                if not name or not xs:
                    continue
                prev = vals.get(name)
                merged = (prev or []) + xs
                vals[name] = merged
    return {k: sum(v) / len(v) for k, v in vals.items() if v}


def pick_signals(raw):
    out = {}
    for label, pat in SIGNAL_PATTERNS:
        rx = re.compile(pat, re.IGNORECASE)
        hits = [(k, v) for k, v in raw.items() if rx.search(k)]
        if hits:
            hits.sort(key=lambda kv: len(kv[0]))
            out[label] = hits[0][1]
    return out


def count_spills(d):
    if not os.path.isdir(d):
        return None
    n = 0
    found = False
    for root, _dirs, files in os.walk(d):
        for fn in files:
            if not (fn.endswith(".asm") or ".asm" in fn):
                continue
            found = True
            try:
                txt = open(os.path.join(root, fn), errors="replace").read()
            except OSError:
                continue
            n += len(re.findall(r"\bspill\b", txt, re.IGNORECASE))
    return n if found else None


def cmd_diagnosis(ctx: Ctx, args) -> int:
    """Turn opt_<id>/baseline vs final into a falsifiable claim check a human can read."""
    kids = [args.kernel] if args.kernel else sorted(ctx.optim.keys())
    if not kids:
        print("diagnosis: no optimization state found", file=sys.stderr)
        return 0
    rc = 0
    for kid in kids:
        optdir = os.path.join(ctx.reports, f"opt_{kid}")
        base_raw = read_metric_csvs(os.path.join(optdir, "baseline"))
        fin_raw = read_metric_csvs(os.path.join(optdir, "final"))
        if not base_raw and not fin_raw:
            print(f"diagnosis: {kid}: no metric CSVs under {ctx.rel(optdir)}/ — skipped", file=sys.stderr)
            rc = max(rc, 1)
            continue
        base, fin = pick_signals(base_raw), pick_signals(fin_raw)

        o = ctx.optim.get(kid) or {}
        diag = o.get("diagnosis") or {}
        dom = (diag.get("dominant_stall") or "").strip()
        blamed, direction = BLAME_DIRECTION.get(re.sub(r"[^a-z]", "", dom.lower()), (None, None))

        b_bench = ctx.records_for("bench", kid, label="baseline")
        f_bench = ctx.records_for("bench", kid, label="final")
        rows = []
        t0 = t1 = None
        if b_bench and f_bench:
            t0 = fnum((b_bench[-1].get("measurements") or {}).get("median_ms"))
            t1 = fnum((f_bench[-1].get("measurements") or {}).get("median_ms"))
        if t0 is None:
            t0 = fnum(o.get("baseline"))
        if t1 is None:
            t1 = fnum((o.get("best") or {}).get("value"))
        if t0 is not None and t1 is not None:
            rows.append(("Time / metric (median)", t0, t1, "down"))

        for label in [s[0] for s in SIGNAL_PATTERNS]:
            if label in base or label in fin:
                want = direction if label == blamed else ""
                rows.append((label, base.get(label), fin.get(label), want))

        sb, sf = count_spills(os.path.join(optdir, "baseline")), count_spills(os.path.join(optdir, "final"))
        if sb is not None or sf is not None:
            rows.append(("Register spill mentions (asm)", sb, sf, ""))

        # Verdict: did the metric the diagnosis BLAMED actually move the way it predicted?
        verdict, why = "unexplained", ""
        moved = None
        if blamed and blamed in base and blamed in fin:
            d = fin[blamed] - base[blamed]
            moved = (d < -1.0) if direction == "down" else (d > 1.0)
        faster = (t0 is not None and t1 is not None and t1 < t0 * 0.98)
        if blamed is None:
            verdict, why = "unchecked", (
                "no `diagnosis.dominant_stall` recorded, so there is no hypothesis to test — "
                "the before/after numbers are shown but nothing was predicted."
            )
        elif moved and faster:
            verdict, why = "supported", (
                f"`{blamed}` moved {direction} as predicted and the measured time fell with it."
            )
        elif moved and not faster:
            verdict, why = "unexplained", (
                f"`{blamed}` moved {direction} as predicted, but the measured time did not improve — "
                "the blamed signal was not the binding constraint."
            )
        elif faster:
            verdict, why = "unexplained", (
                f"the kernel got faster, but `{blamed}` did not move as predicted — the speedup came "
                "from somewhere other than the diagnosed bottleneck. Re-diagnose before generalising."
            )
        else:
            verdict, why = "unexplained", "neither the blamed signal nor the runtime moved materially."

        out = [
            f"# {kid} — optimization diagnosis check",
            "",
            "<!-- GENERATED by `.sycl/scripts/evidence.sh diagnosis`. Do not hand-edit: regenerate. -->",
            "",
            f"**Claim under test:** bottleneck `{diag.get('bottleneck_class','unknown')}`"
            + (f", dominated by `{dom}`" if dom else "")
            + ".",
            "",
            f"- Baseline profile: `{ctx.rel(os.path.join(optdir,'baseline'))}/`"
            + (f" · bench `{b_bench[-1]['run_id']}`" if b_bench else " · _no bench record_"),
            f"- Final profile: `{ctx.rel(os.path.join(optdir,'final'))}/`"
            + (f" · bench `{f_bench[-1]['run_id']}`" if f_bench else " · _no bench record_"),
            f"- Kept trials: {sum(1 for t in (o.get('trials') or []) if t.get('decision')=='keep')}"
            f" of {len(o.get('trials') or [])} · stop reason: `{o.get('stop_reason','-')}`",
            f"- Best commit: `{(o.get('best') or {}).get('commit','-')}`",
            "",
            "| Signal | Baseline | Final | Δ | Predicted | Note |",
            "|---|---:|---:|---:|---|---|",
        ]
        for label, a, b, want in rows:
            fa = "—" if a is None else f"{a:,.4g}"
            fb = "—" if b is None else f"{b:,.4g}"
            if a is None or b is None:
                delta = "—"
            elif "%" in label:
                delta = f"{b-a:+.2f} pp"
            elif a:
                delta = f"{(b-a)/a*100:+.1f}%"
            else:
                delta = f"{b-a:+.4g}"
            note = "**the blamed signal**" if (blamed and label == blamed) else ""
            out.append(f"| {label} | {fa} | {fb} | {delta} | {want or '—'} | {note} |")

        out += [
            "",
            f"**Verdict: {verdict}.** {why}",
            "",
            "_Signals are averaged across kernel instances from the `*_transposed.csv` counter files "
            "in each profile directory; spill counts are occurrences of `spill` in the IGC asm dump. "
            "The raw files beside this report are the primary evidence — this table is a reading aid._",
            "",
        ]
        os.makedirs(optdir, exist_ok=True)
        dst = os.path.join(optdir, "DIAGNOSIS.md")
        with open(dst, "w") as fh:
            fh.write("\n".join(out))
        print(f"diagnosis: {kid}: {verdict} -> {ctx.rel(dst)}")
    return rc


# ---------------------------------------------------------------------------- audit --------------

def _fmt_rec_link(ctx: Ctx, r):
    if not r:
        return "—"
    log = r.get("log", "")
    return f"[`{r['run_id']}`]({log})" if log else f"`{r['run_id']}`"


def cmd_audit(ctx: Ctx, args) -> int:
    """AUDIT.md — the page a reviewer reads beside FINAL_REPORT.md to check every claim."""
    findings = collect_findings(ctx)
    fails = [x for x in findings if x.severity == "fail"]
    warns = [x for x in findings if x.severity == "warn"]
    proj = ctx.project.get("name", "(project)")
    env = ctx.project.get("env") or {}

    L = [
        f"# {proj} — Evidence & Audit Index",
        "",
        "<!-- GENERATED by `.sycl/scripts/evidence.sh audit`. Do not hand-edit: regenerate. -->",
        "",
        "`FINAL_REPORT.md` says what was achieved. **This page says where to check it.** Every claim "
        "below links to the run record that produced it and to the raw, unedited log the machine "
        "printed. Nothing here has to be taken on trust: re-run "
        "`.sycl/scripts/evidence.sh verify` to re-hash every log and re-check every claim.",
        "",
        f"**Generated:** {utcnow()} · **Phase:** `{ctx.project.get('phase','-')}` · "
        f"**Records:** {len(ctx.records)}",
        "",
        "## 0. Verification status",
        "",
        f"- **{len(fails)} failure(s)**, **{len(warns)} warning(s)** across "
        f"{len(ctx.kernels)} kernel(s).",
    ]
    if fails:
        L.append("- Failures (a claim with no evidence, or evidence that no longer hashes):")
        L += [f"  - **[{x.check}] {x.subject}** — {x.message}" for x in fails]
    if warns:
        L.append("- Warnings (evidence exists but is weaker than it should be):")
        L += [f"  - [{x.check}] {x.subject} — {x.message}" for x in warns]
    if not findings:
        L.append("- **All claims backed; all log hashes verified.**")

    # --- environment -----------------------------------------------------------------------------
    L += [
        "",
        "## 1. Where the numbers were measured",
        "",
        "Two numbers are only comparable when they carry the same fingerprint. An unpinned GPU clock "
        "makes a benchmark unreproducible, so it is called out here rather than buried.",
        "",
        "| Fingerprint | GPU | arch | icpx | Freq pinned | Runs |",
        "|---|---|---|---|---|---:|",
    ]
    if ctx.envs:
        for e in ctx.envs.values():
            used = sum(1 for r in ctx.records if r.get("env_fingerprint") == e.get("id"))
            pinned = e.get("freq_pinned")
            mark = "yes" if pinned is True else (f"**{pinned}**" if pinned is not None else "?")
            L.append(f"| [`{e.get('id')}`](evidence/env/{e.get('id')}.json) | {e.get('gpu','?')} | "
                     f"{e.get('arch','?')} | {e.get('icpx','?')} | {mark} | {used} |")
    else:
        L.append(f"| _none captured_ | {env.get('gpu','?')} | {env.get('arch','?')} | "
                 f"{env.get('icpx','?')} | {env.get('freq_pinned','?')} | 0 |")

    # --- correctness -----------------------------------------------------------------------------
    L += [
        "",
        "## 2. Correctness — how do I know the tests really passed?",
        "",
        "The verdict column is the **process exit code**, not the agent's opinion. `Measured err` "
        "next to `Tolerance` is the line worth reading: it turns PASS into *PASS with margin*.",
        "",
        "| Kernel | Verdict | Exit | Measured err | Tolerance | Reference oracle | Commit | Raw log |",
        "|---|---|---:|---:|---|---|---|---|",
    ]
    for kid in sorted(ctx.kernels):
        k = ctx.kernels[kid]
        if not _kernel_active(k):
            L.append(f"| {kid} | _{k.get('status')}_ | — | — | — | — | — | — |")
            continue
        ut = k.get("unit_test") or {}
        recs = ctx.resolve(ut.get("evidence")) or ctx.records_for("test", kid)
        r = recs[-1] if recs else None
        if not r:
            L.append(f"| {kid} | **{ut.get('result','-')}** | — | — | {ut.get('tolerance','-')} | "
                     f"— | — | **NO RECORD** |")
            continue
        m = r.get("measurements") or {}
        tol = m.get("tolerance") or {}
        toltxt = ", ".join(f"{k2}={v}" for k2, v in tol.items() if k2 != "source") or \
            (ut.get("tolerance") or "—")
        err = m.get("max_abs_err")
        L.append(
            f"| {kid} | {'PASS' if r.get('exit_code')==0 else '**FAIL**'} | {r.get('exit_code')} | "
            f"{err if err is not None else '—'} | {toltxt} | {m.get('reference','—')} | "
            f"`{r.get('commit','—')}`{' *(dirty)*' if r.get('dirty') else ''} | "
            f"[log]({r.get('log','')}) |"
        )

    # --- performance -----------------------------------------------------------------------------
    L += [
        "",
        "## 3. Performance — are the benchmark numbers real?",
        "",
        "Each row is backed by a record holding **every timed iteration**, the warm-up/iteration "
        "policy, the exact command, and the machine fingerprint — so the median can be recomputed "
        "and the run repeated.",
        "",
        "| Kernel | Baseline | Final | Change | Shapes | Iters | Baseline record | Final record |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for kid in sorted(ctx.kernels):
        k = ctx.kernels[kid]
        if not _kernel_active(k):
            continue
        perf = k.get("performance") or {}
        ev = perf.get("evidence") or {}
        b = ctx.resolve(ev.get("baseline")) or ctx.records_for("bench", kid, label="baseline")
        o = ctx.resolve(ev.get("optimized")) or ctx.records_for("bench", kid, label="final")
        shapes = {(r.get("measurements") or {}).get("shape") for r in ctx.records_for("bench", kid)}
        shapes.discard(None)
        t0 = fnum((b[-1].get("measurements") or {}).get("median_ms")) if b else None
        t1 = fnum((o[-1].get("measurements") or {}).get("median_ms")) if o else None
        chg = f"{t0/t1:.2f}x" if (t0 and t1) else "—"
        iters = (o[-1].get("measurements") or {}).get("iters") if o else None
        L.append(
            f"| {kid} | {perf.get('baseline','—')} | {perf.get('optimized','—')} | {chg} | "
            f"{len(shapes) or '—'} | {iters or '—'} | "
            f"{_fmt_rec_link(ctx, b[-1] if b else None)} | {_fmt_rec_link(ctx, o[-1] if o else None)} |"
        )

    L += ["", "### End-to-end", "",
          "| Snapshot | Total wall-clock | Cases | Record |", "|---|---:|---:|---|"]
    for label, snap in (("baseline", ctx.e2e_baseline), ("final", ctx.e2e_final)):
        if not snap:
            L.append(f"| {label} | _not captured_ | — | — |")
            continue
        recs = ctx.resolve(snap.get("evidence")) or ctx.records_for("e2e", label)
        L.append(f"| {label} | {snap.get('total_wallclock_ms','—')} ms | "
                 f"{len(snap.get('cases') or []) or 1} | "
                 f"{', '.join(_fmt_rec_link(ctx, r) for r in recs) or '**NO RECORD**'} |")

    # --- optimization direction ------------------------------------------------------------------
    L += [
        "",
        "## 4. Optimization — did it go in the right direction?",
        "",
        "Each optimization stated a hypothesis about the bottleneck. `DIAGNOSIS.md` puts the "
        "before/after hardware counters beside that hypothesis, so the claim is **falsifiable**: a "
        "kernel that got faster while the blamed metric never moved is marked `unexplained` rather "
        "than narrated away.",
        "",
        "| Kernel | Diagnosed bottleneck | Trials (kept) | Stop reason | Before/after profile | Check |",
        "|---|---|---:|---|---|---|",
    ]
    for kid in sorted(ctx.optim):
        o = ctx.optim[kid]
        d = o.get("diagnosis") or {}
        trials = o.get("trials") or []
        kept = sum(1 for t in trials if t.get("decision") == "keep")
        optdir = f"opt_{kid}"
        has_b = os.path.isdir(os.path.join(ctx.reports, optdir, "baseline"))
        has_f = os.path.isdir(os.path.join(ctx.reports, optdir, "final"))
        prof = " / ".join(
            [f"[baseline]({optdir}/baseline)" if has_b else "**missing**",
             f"[final]({optdir}/final)" if has_f else "**missing**"])
        diag_path = os.path.join(ctx.reports, optdir, "DIAGNOSIS.md")
        if os.path.exists(diag_path):
            txt = open(diag_path, errors="replace").read()
            m = re.search(r"\*\*Verdict:\s*(\w+)", txt)
            check = f"[{m.group(1) if m else 'see'}]({optdir}/DIAGNOSIS.md)"
        else:
            check = "**no DIAGNOSIS.md**"
        L.append(f"| {kid} | {d.get('bottleneck_class','?')}"
                 f"{' / ' + d['dominant_stall'] if d.get('dominant_stall') else ''} | "
                 f"{len(trials)} ({kept}) | `{o.get('stop_reason','-')}` | {prof} | {check} |")
    if not ctx.optim:
        L.append("| _no optimization state yet_ | — | — | — | — | — |")

    # --- reproduce -------------------------------------------------------------------------------
    L += [
        "",
        "## 5. Reproduce it yourself",
        "",
        "Every record stores the exact command, the commit and the runner it used. To repeat any "
        "measurement:",
        "",
        "```bash",
        ".sycl/scripts/evidence.sh show <run-id>      # command, commit, env, verdict",
        ".sycl/scripts/evidence.sh verify             # re-hash every log, re-check every claim",
        "git checkout <commit>                        # the exact code that produced the number",
        ".sycl/scripts/run.sh bench \"<command>\"       # run it again on the same machine",
        "```",
        "",
        "## 6. Full record index",
        "",
        "| Run id | Class | Subject | Label | When | Verdict | Commit | Log |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in ctx.records:
        L.append(f"| `{r['run_id']}` | {r.get('class')} | {r.get('subject')} | "
                 f"{r.get('label','—')} | {r.get('ts','')} | "
                 f"{r.get('verdict')} ({r.get('exit_code')}) | `{r.get('commit','—')}` | "
                 f"[log]({r.get('log','')}) |")
    if not ctx.records:
        L.append("| _no run records captured — nothing in this report is independently verifiable_ "
                 "| | | | | | | |")
    L.append("")

    os.makedirs(ctx.reports, exist_ok=True)
    dst = os.path.join(ctx.reports, "AUDIT.md")
    with open(dst, "w") as fh:
        fh.write("\n".join(L))
    print(f"audit: {len(ctx.records)} record(s), {len(fails)} failure(s), {len(warns)} warning(s) "
          f"-> {ctx.rel(dst)}")
    return 0


def cmd_list(ctx: Ctx, args) -> int:
    for r in ctx.records_for(args.cls, args.subject):
        m = r.get("measurements") or {}
        extra = m.get("shape") or m.get("median_ms") or ""
        print(f"{r['run_id']}\t{r.get('class')}\t{r.get('subject')}\t{r.get('label','-')}\t"
              f"{r.get('verdict')}({r.get('exit_code')})\t{r.get('commit','-')}\t{extra}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(prog="evidence_audit.py", add_help=True)
    p.add_argument("command", choices=["manifest", "verify", "audit", "diagnosis", "list"])
    p.add_argument("--sycl-dir", default=".sycl")
    p.add_argument("--strict", action="store_true")
    p.add_argument("--class", dest="cls")
    p.add_argument("--subject")
    p.add_argument("--kernel")
    # argparse will not reliably bind a trailing positional that follows an option, so the optional
    # kernel argument of `diagnosis` is taken from the leftovers.
    args, extra = p.parse_known_args()
    if not args.kernel and extra:
        args.kernel = extra[0]

    ctx = Ctx(args.sycl_dir)
    return {
        "manifest": cmd_manifest,
        "verify": cmd_verify,
        "audit": cmd_audit,
        "diagnosis": cmd_diagnosis,
        "list": cmd_list,
    }[args.command](ctx, args)


if __name__ == "__main__":
    sys.exit(main())
