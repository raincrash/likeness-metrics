"""likeness-metrics: tables and comparisons over saved reports, and model weights."""

from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path

import torch

from . import protocols, weights
from .report import Report, compare, table


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="likeness-metrics", description=__doc__)
    ap.add_argument("--debug", action="store_true", help="show full tracebacks instead of one-line errors")
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("table", help="one row per report, one column per metric")
    t.add_argument("reports", nargs="+")
    t.add_argument("--metrics", nargs="+")
    t.add_argument("--latex", action="store_true")
    t.add_argument("--digits", type=int, default=3)
    t.add_argument("--no-ci", action="store_true")

    c = sub.add_parser("compare", help="paired bootstrap of A - B on shared samples")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--metrics", nargs="+")

    w = sub.add_parser("weights", help="list or fetch model weights (stored in a user cache, never the repo)")
    wsub = w.add_subparsers(dest="wcmd", required=True)
    wsub.add_parser("list")
    f = wsub.add_parser("fetch")
    f.add_argument("names", nargs="+")
    f.add_argument("--accept-licence", action="store_true", help="accept each licence without asking")
    f.add_argument("--allow-unpinned", action="store_true", help="fetch weights with no pinned checksum yet")
    f.add_argument("--from", dest="source", metavar="FILE",
                   help="copy a file you already have (e.g. from ~/.cache/torch/hub) instead of downloading")

    e = sub.add_parser("eval", help="score a method's outputs under a protocol and save the report")
    e.add_argument("protocol", help="e.g. insta-heldout-v1, paired-images-v1 (see: likeness-metrics protocols)")
    e.add_argument("--renders", help="the method's outputs, named like the ground-truth frames")
    e.add_argument("--gt", help="ground truth: image folder, clip folders or .npy sequences, per protocol")
    e.add_argument("--data", help="dataset folder (dataset protocols such as insta-heldout)")
    e.add_argument("--landmarks", help="JSON of ground-truth landmarks: adds per-region scores")
    e.add_argument("--driver", help="driving frames (cross-reenact)")
    e.add_argument("--source", help="photo of the avatar's person (cross-reenact)")
    e.add_argument("--real", help="real images for FID, KID and CMMD (cross-reenact)")
    e.add_argument("--audio", help="folder of <clip>.wav, 16 kHz (talking-video)")
    e.add_argument("--pred", help="predictions: <seq>.npy sequences (speech-3d) or <id>.obj meshes (scan-to-mesh)")
    e.add_argument("--lip-vertices", dest="lip_vertices", help="lip vertex indices (speech-3d)")
    e.add_argument("--upper-vertices", dest="upper_vertices", help="upper-face vertex indices (speech-3d)")
    e.add_argument("--templates", help="neutral template(s) for FDD (speech-3d; default: first GT frame)")
    e.add_argument("--method", required=True, help="the name the report and tables use")
    e.add_argument("--out", required=True, help="report JSON to write")
    e.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="protocol parameters (JSON values); any change shows in the protocol hash")
    e.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                   help="cpu (float64, default without CUDA), cuda, or mps (float32)")
    sub.add_parser("protocols", help="list protocols and their parameters")

    args = ap.parse_args(argv)
    if args.debug:
        return _run(args)
    try:
        _run(args)
    except (ValueError, TypeError, KeyError, OSError) as e:  # user errors: one line, no traceback
        msg = e.args[0] if isinstance(e, KeyError) and e.args else e  # str(KeyError) keeps repr quotes
        sys.exit(f"error: {msg}  (--debug shows the traceback)")


def _run(args) -> None:
    if args.cmd == "weights":
        _weights(args)
    elif args.cmd == "protocols":
        for name, cls in protocols.PROTOCOLS.items():
            print(f"{name}-v{cls.version}  inputs: {', '.join(cls.inputs)}")
            for k, v in cls.defaults.items():
                print(f"    {k} = {json.dumps(v)}")
    elif args.cmd == "eval":
        _eval(args)
    elif args.cmd == "table":
        reports = [Report.load(p) for p in args.reports]
        print(table(reports, args.metrics, fmt="latex" if args.latex else "markdown", digits=args.digits,
                    ci=not args.no_ci))
    else:
        a, b = Report.load(args.a), Report.load(args.b)
        warned = False
        for m in args.metrics or [m for m in a.summary if m in b.summary]:
            r = compare(a, b, m)
            if r.n < 10 and not warned:
                print(f"warning: only {r.n} paired samples; bootstrap p-values and intervals are unreliable "
                      "below ~10", file=sys.stderr)
                warned = True
            verdict = ""
            if r.ci[0] > 0 or r.ci[1] < 0:  # only when the interval excludes no difference
                better = {"higher": r.delta > 0, "lower": r.delta < 0}.get(a.directions.get(m, ""))
                verdict = "" if better is None else f"  ({a.method if better else b.method} better)"
            else:
                verdict = "  (no significant difference)"
            print(f"{m}: {a.method} - {b.method} = {r.delta:+.4g}  "
                  f"{r.ci_level:.0%} CI [{r.ci[0]:+.4g}, {r.ci[1]:+.4g}]  p = {r.p_value:.3g}  n = {r.n}{verdict}")


def _eval(args) -> None:
    cls = protocols.get(args.protocol)
    params = {}
    for kv in args.set:
        key, eq, value = kv.partition("=")
        if not eq or not key:
            sys.exit(f"--set expects KEY=VALUE, got {kv!r}")
        try:
            params[key] = json.loads(value)
        except json.JSONDecodeError:  # a bare word is a string: --set crop=none
            params[key] = value
    kwargs = {"with_regions": args.landmarks is not None} if "landmarks" in cls.inputs else {}
    proto = cls(args.device, **kwargs, **params)
    required = [k for k, p in inspect.signature(proto.samples).parameters.items() if p.default is p.empty]
    missing = [k for k in required if getattr(args, k, None) is None]
    if missing:
        sys.exit(f"{proto.id} needs " + ", ".join("--" + k.replace("_", "-") for k in missing))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)  # before scoring, so a bad path fails fast
    inputs = {k: getattr(args, k) for k in cls.inputs if getattr(args, k, None) is not None}
    report = proto.evaluate(proto.samples(**inputs), args.method)
    report.save(args.out)
    print(table([report]))
    print(f"\n{proto.id} ({proto.hash}), {len(report.sample_ids)} samples -> {args.out}")


def _weights(args) -> None:
    if args.wcmd == "list":
        for w in weights.REGISTRY.values():
            try:
                state = str(weights.path(w.name))
            except FileNotFoundError:
                state = "not fetched"
            use = {True: "commercial ok", False: "NON-COMMERCIAL", None: "terms unstated"}[w.commercial]
            print(f"{w.name:20} {w.used_by:28} {use:15} {state}")
        print(f"\ncache: {weights.home()}")
        return
    if args.source and len(args.names) != 1:
        sys.exit("--from takes exactly one weights name")
    for name in args.names:
        w = weights.REGISTRY.get(name)
        accept = args.accept_licence
        if w and not accept and sys.stdin.isatty():
            accept = input(f"{name}: {w.licence}\n  {w.licence_url}\nAccept? [y/N] ").strip().lower() == "y"
        try:
            p = weights.fetch(name, accept_licence=accept, allow_unpinned=args.allow_unpinned, source=args.source)
        except (KeyError, PermissionError, ValueError) as e:
            sys.exit(str(e.args[0]) if isinstance(e, KeyError) and e.args else str(e))
        print(f"{name}: {p}")
        if w and w.sha256 is None:
            sha = json.loads((p.parent / "accepted.json").read_text())["sha256"]
            print(f"  unpinned; sha256 {sha}")


if __name__ == "__main__":
    main()
