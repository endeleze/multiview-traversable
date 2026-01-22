#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re
from pathlib import Path
from typing import List, Tuple

from flask import Flask, render_template, request, send_file, abort

DEFAULT_OUT_ROOT = os.environ.get(
    "WALKABLE_OUT_ROOT",
    "/mnt/data/floorplan-reconstruction/outputs/walkable_masks_tokenmatch",
)

IMG_ID_RE = re.compile(r"^i\d+_\d+$")

app = Flask(__name__, template_folder="templates")


def safe_under(base: Path, p: Path) -> Path:
    base = base.resolve()
    p = p.resolve()
    if not str(p).startswith(str(base)):
        raise ValueError("Path traversal detected")
    return p


def list_scans(out_root: Path) -> List[str]:
    d = out_root / "masks"
    if not d.exists():
        return []
    return sorted([p.name for p in d.iterdir() if p.is_dir()])


def list_panos(out_root: Path, scan_id: str) -> List[str]:
    d = out_root / "masks" / scan_id
    if not d.exists():
        return []
    return sorted([p.name for p in d.iterdir() if p.is_dir()])


def list_views(out_root: Path, scan_id: str, pano_id: str) -> List[str]:
    d = out_root / "masks" / scan_id / pano_id
    if not d.exists():
        return []
    views = []
    for p in d.iterdir():
        if p.is_file() and p.suffix.lower() == ".png":
            stem = p.stem
            if IMG_ID_RE.match(stem):
                views.append(stem)

    def key(v: str) -> Tuple[int, int]:
        a, b = v[1:].split("_")
        return int(a), int(b)

    views.sort(key=key)
    return views


def montage_file(out_root: Path, scan_id: str, pano_id: str) -> Path:
    return out_root / "montages" / f"{scan_id}_{pano_id}_montage_walkable.png"


@app.route("/")
def home():
    out_root = Path(request.args.get("out_root", DEFAULT_OUT_ROOT))
    scans = list_scans(out_root)

    if not scans:
        return render_template(
            "home.html",
            out_root=str(out_root),
            scans=[],
            scan_id="",
            panos=[],
            pano_id="",
            views=[],
            view_id="",
            montage_exists=False,
        )

    scan_id = request.args.get("scan", scans[0])
    if scan_id not in scans:
        scan_id = scans[0]

    panos = list_panos(out_root, scan_id)
    pano_id = request.args.get("pano", panos[0] if panos else "")
    if pano_id and pano_id not in panos:
        pano_id = panos[0] if panos else ""

    views = list_views(out_root, scan_id, pano_id) if pano_id else []
    view_id = request.args.get("view", views[0] if views else "")
    if view_id and view_id not in views:
        view_id = views[0] if views else ""

    m_exists = bool(pano_id) and montage_file(out_root, scan_id, pano_id).exists()

    return render_template(
        "home.html",
        out_root=str(out_root),
        scans=scans,
        scan_id=scan_id,
        panos=panos,
        pano_id=pano_id,
        views=views,
        view_id=view_id,
        montage_exists=m_exists,
    )


@app.route("/asset/mask")
def asset_mask():
    out_root = Path(request.args.get("out_root", DEFAULT_OUT_ROOT))
    scan_id = request.args.get("scan", "")
    pano_id = request.args.get("pano", "")
    view_id = request.args.get("view", "")

    if not (scan_id and pano_id and view_id and IMG_ID_RE.match(view_id)):
        abort(400)

    p = out_root / "masks" / scan_id / pano_id / f"{view_id}.png"
    p = safe_under(out_root, p)
    if not p.exists():
        abort(404)
    return send_file(str(p), mimetype="image/png", conditional=True)


@app.route("/asset/montage")
def asset_montage():
    out_root = Path(request.args.get("out_root", DEFAULT_OUT_ROOT))
    scan_id = request.args.get("scan", "")
    pano_id = request.args.get("pano", "")

    if not (scan_id and pano_id):
        abort(400)

    p = montage_file(out_root, scan_id, pano_id)
    p = safe_under(out_root, p)
    if not p.exists():
        abort(404)
    return send_file(str(p), mimetype="image/png", conditional=True)


@app.route("/api/views")
def api_views():
    out_root = Path(request.args.get("out_root", DEFAULT_OUT_ROOT))
    scan_id = request.args.get("scan", "")
    pano_id = request.args.get("pano", "")
    if not (scan_id and pano_id):
        return {"views": []}
    return {"views": list_views(out_root, scan_id, pano_id)}


if __name__ == "__main__":
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "5001"))
    app.run(host=host, port=port, debug=False)
