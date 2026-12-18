"""Django views and JSON APIs for SIMQKE-1 and SIMQKE-II Web Studio."""
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import zipfile

import numpy as np
from django.http import FileResponse, Http404, HttpRequest, HttpResponse, JsonResponse
from django.shortcuts import get_object_or_404, render
from django.views.decorators.http import require_GET, require_http_methods, require_POST

from simqke_core.peer_io import (
    at2_to_simqke1_target,
    at2_to_simqke2_conditioning,
    parse_nga_west2_csv,
    parse_peer_at2,
    parse_sgmd_xlsx,
)
from simqke_core.simqke1 import (
    Simqke1Config,
    export_simqke1_at2,
    export_simqke1_csv,
    parse_simqke1_dat,
    run_simqke1,
)
from simqke_core.simqke2 import (
    Simqke2Config,
    export_simqke2_csv,
    export_simqke2_tym,
    parse_simqke2_dat,
    parse_simqke2_sdf,
    parse_simqke2_tym,
    run_simqke2,
)
from .models import SimulationRun

APP_DOCS_DIR = Path(__file__).resolve().parents[1] / "docs"
ARCHIVE_ROOT = Path(__file__).resolve().parents[2] / "SIMQKE - ALL"
LEGACY_SIMQKE1_DAT = ARCHIVE_ROOT / "SIMQKE1" / "PCDOS" / "INPUT" / "SIMQKE.DAT"
LEGACY_SIMQKE2_SAMPLES = ARCHIVE_ROOT / "simqke2.1" / "samples"

def _doc_path(filename: str, fallback: Path) -> Path:
    local = APP_DOCS_DIR / filename
    return local if local.is_file() else fallback


DOC_CATALOG = [
    # Modern Web Studio Guides
    {
        "slug": "install-guide",
        "section": "modern",
        "title": "Installation & Local Setup Guide",
        "description": "Step-by-step instructions to install, configure, test, and run SIMQKE Web Studio locally on macOS and Windows.",
        "badge": "PDF • Modern",
        "paths": [APP_DOCS_DIR / "SIMQKE_Installation_and_Setup_Guide.pdf"],
        "content_type": "application/pdf",
        "viewable": True,
    },
    {
        "slug": "user-guide",
        "section": "modern",
        "title": "SIMQKE Web Studio User Guide",
        "description": "Complete manual for SIMQKE-1, SIMQKE-II v2.1, Booth (1999) fixes, and importing PEER NGA-West2 & SGMD files.",
        "badge": "PDF • Modern",
        "paths": [APP_DOCS_DIR / "SIMQKE_User_Guide.pdf"],
        "content_type": "application/pdf",
        "viewable": True,
    },
    # Original SIMQKE-1 Manuals & Notes
    {
        "slug": "simqke1-manual",
        "section": "legacy_simqke1",
        "title": "SIMQKE-1 Original User Manual (MIT 1976)",
        "description": "Gasparini & Vanmarcke, Research Report R76-4: Simulated Earthquake Motions Compatible With Prescribed Response Spectra.",
        "badge": "PDF • Legacy",
        "paths": [APP_DOCS_DIR / "SIMQKE-1.pdf", ARCHIVE_ROOT / "SIMQKE-1.pdf"],
        "content_type": "application/pdf",
        "viewable": True,
    },
    {
        "slug": "simqke1-booth",
        "section": "legacy_simqke1",
        "title": "SIMQKE-1 Corrections & Modifications (Booth, 1999)",
        "description": "Edmund Booth's review and fixes for baseline correction, intensity envelopes, and multi-record generation.",
        "badge": "PDF • Legacy",
        "paths": [APP_DOCS_DIR / "simqk1-booth.pdf", ARCHIVE_ROOT / "SIMQKE1" / "simqk1-booth.pdf"],
        "zip_source": (APP_DOCS_DIR / "SIMQKE1.zip", "SIMQKE1/simqk1-booth.pdf"),
        "content_type": "application/pdf",
        "viewable": True,
    },
    {
        "slug": "simqke1-errors",
        "section": "legacy_simqke1",
        "title": "SIMQKE-1 Known Errors & Errata",
        "description": "Historical notes documenting known issues in the original Fortran 77 SIMQKE-1 distribution.",
        "badge": "PDF • Legacy",
        "paths": [APP_DOCS_DIR / "simqk-errors.pdf", ARCHIVE_ROOT / "SIMQKE1" / "simqk-errors.pdf"],
        "zip_source": (APP_DOCS_DIR / "SIMQKE1.zip", "SIMQKE1/simqk-errors.pdf"),
        "content_type": "application/pdf",
        "viewable": True,
    },
    {
        "slug": "simqke1-bug-rpt",
        "section": "legacy_simqke1",
        "title": "SIMQKE-1 Bug Report & Fortran Patches (bug_rpt.txt)",
        "description": "Detailed technical notes and Fortran source excerpts for Booth's 1999 corrections.",
        "badge": "TXT • Legacy",
        "paths": [APP_DOCS_DIR / "bug_rpt.txt", ARCHIVE_ROOT / "SIMQKE1" / "bug_rpt.txt"],
        "zip_source": (APP_DOCS_DIR / "SIMQKE1.zip", "SIMQKE1/bug_rpt.txt"),
        "content_type": "text/plain; charset=utf-8",
        "viewable": True,
    },
    {
        "slug": "simqke1-readme",
        "section": "legacy_simqke1",
        "title": "SIMQKE-1 NISEE Distribution README",
        "description": "Original UC Berkeley / NISEE program summary, platform notes, and bibliographic references.",
        "badge": "TXT • Legacy",
        "paths": [APP_DOCS_DIR / "README.TXT", ARCHIVE_ROOT / "SIMQKE1" / "README.TXT"],
        "zip_source": (APP_DOCS_DIR / "SIMQKE1.zip", "SIMQKE1/README.TXT"),
        "content_type": "text/plain; charset=utf-8",
        "viewable": True,
    },
    # Original SIMQKE-II Manuals & Notes
    {
        "slug": "simqke2-v21-manual",
        "section": "legacy_simqke2",
        "title": "SIMQKE-II Version 2.1 User's Manual (1999)",
        "description": "Vanmarcke, Fenton & Heredia-Zavoni (Princeton University, March 1999): Conditioned Earthquake Ground Motion Simulator.",
        "badge": "PDF • Legacy",
        "paths": [APP_DOCS_DIR / "SIMQKE-II-V2-1.pdf", ARCHIVE_ROOT / "SIMQKE-II-V2-1.pdf"],
        "content_type": "application/pdf",
        "viewable": True,
    },
    {
        "slug": "simqke2-v2-manual",
        "section": "legacy_simqke2",
        "title": "SIMQKE-II Version 2.0 User's Manual",
        "description": "Earlier Version 2.0 reference manual for SIMQKE-II.",
        "badge": "PDF • Legacy",
        "paths": [APP_DOCS_DIR / "SIMQKE-II-V2.pdf", ARCHIVE_ROOT / "SIMQKE-II-V2.pdf"],
        "content_type": "application/pdf",
        "viewable": True,
    },
    {
        "slug": "simqke2-readme",
        "section": "legacy_simqke2",
        "title": "SIMQKE-II v2.1 Distribution README",
        "description": "Original Princeton / Dalhousie / UNAM overview, input summary, and UNIX/Windows build notes.",
        "badge": "TXT • Legacy",
        "paths": [APP_DOCS_DIR / "readme.txt", ARCHIVE_ROOT / "simqke2.1" / "readme.txt"],
        "zip_source": (APP_DOCS_DIR / "SIMQKE2.zip", "simqke2.1/readme.txt"),
        "content_type": "text/plain; charset=utf-8",
        "viewable": True,
    },
    # Original Legacy Software Archives (ZIP)
    {
        "slug": "simqke1-archive-zip",
        "section": "archives",
        "title": "SIMQKE-1 Legacy Source & Samples Archive",
        "description": "Original SIMQKE-1 Fortran 77 source code (PC-DOS, IBM, VAX), sample input/output files, and documentation archive.",
        "badge": "ZIP • Archive",
        "paths": [APP_DOCS_DIR / "SIMQKE1.zip", ARCHIVE_ROOT / "SIMQKE1.zip"],
        "content_type": "application/zip",
        "viewable": False,
    },
    {
        "slug": "simqke2-archive-zip",
        "section": "archives",
        "title": "SIMQKE-II Legacy Source & Samples Archive",
        "description": "Original SIMQKE-II v2.1 Fortran 77 source code, sample decks (examp.dat, psdc1.sdf, comp1.tym), and PostScript files.",
        "badge": "ZIP • Archive",
        "paths": [APP_DOCS_DIR / "SIMQKE2.zip"],
        "content_type": "application/zip",
        "viewable": False,
    },
]
DOC_BY_SLUG = {d["slug"]: d for d in DOC_CATALOG}

EXTRA_DOC_TYPES = {
    ".pdf": ("application/pdf", "PDF", True),
    ".txt": ("text/plain; charset=utf-8", "TXT", True),
    ".md": ("text/plain; charset=utf-8", "MD", True),
    ".zip": ("application/zip", "ZIP", False),
}


def _inspect_doc_entry(entry: Dict[str, Any]) -> Tuple[bool, str, int, Optional[Path]]:
    """Return (exists, filename, size_bytes, disk_path_or_none) supporting direct files or zip members."""
    for candidate in entry["paths"]:
        if candidate.is_file():
            return True, candidate.name, candidate.stat().st_size, candidate
    zip_src = entry.get("zip_source")
    if zip_src:
        zpath, member = zip_src
        if zpath.is_file():
            try:
                with zipfile.ZipFile(zpath) as zf:
                    info = zf.getinfo(member)
                    return True, Path(member).name, info.file_size, None
            except KeyError:
                pass
    return False, entry["paths"][0].name, 0, None


def _read_text_from_disk_or_zip(disk_path: Path, zip_path: Path, member: str) -> Optional[str]:
    if disk_path.is_file():
        return disk_path.read_text(encoding="latin-1")
    if zip_path.is_file():
        try:
            with zipfile.ZipFile(zip_path) as zf:
                return zf.read(member).decode("latin-1")
        except KeyError:
            return None
    return None


def _fmt_size(nbytes: int) -> str:
    if nbytes >= 1024 * 1024:
        return f"{nbytes / (1024 * 1024):.1f} MB"
    if nbytes >= 1024:
        return f"{nbytes / 1024:.0f} KB"
    return f"{nbytes} B"


def index(request: HttpRequest) -> HttpResponse:
    recent_runs = SimulationRun.objects.all()[:15]
    return render(request, "simulator/index.html", {"recent_runs": recent_runs})


def docs_page(request: HttpRequest) -> HttpResponse:
    grouped: Dict[str, List[Dict[str, Any]]] = {
        "modern": [],
        "legacy_simqke1": [],
        "legacy_simqke2": [],
        "archives": [],
        "extra": [],
    }
    cataloged_names = set()
    for entry in DOC_CATALOG:
        exists, filename, size_bytes, _ = _inspect_doc_entry(entry)
        for c in entry["paths"]:
            cataloged_names.add(c.name.lower())
        if not exists:
            continue
        grouped[entry["section"]].append(
            {
                "slug": entry["slug"],
                "title": entry["title"],
                "description": entry["description"],
                "badge": entry["badge"],
                "filename": filename,
                "exists": True,
                "size": _fmt_size(size_bytes),
                "viewable": entry["viewable"],
            }
        )

    # Auto-discover any extra PDF/TXT/MD/ZIP files added directly into simqke_app/docs/
    if APP_DOCS_DIR.is_dir():
        for p in sorted(APP_DOCS_DIR.iterdir(), key=lambda x: x.name.lower()):
            if not p.is_file() or p.name.startswith("."):
                continue
            if p.name.lower() in cataloged_names:
                continue
            ext = p.suffix.lower()
            if ext not in EXTRA_DOC_TYPES:
                continue
            _, label, viewable = EXTRA_DOC_TYPES[ext]
            grouped["extra"].append(
                {
                    "filename": p.name,
                    "title": p.stem.replace("_", " ").replace("-", " "),
                    "badge": f"{label} • Custom",
                    "size": _fmt_size(p.stat().st_size),
                    "viewable": viewable,
                }
            )

    return render(request, "simulator/docs.html", {"docs": grouped})


@require_GET
def doc_file(request: HttpRequest, doc_slug: str) -> HttpResponse:
    entry = DOC_BY_SLUG.get(doc_slug)
    if not entry:
        raise Http404("Document not found.")
    exists, filename, _, disk_path = _inspect_doc_entry(entry)
    if not exists:
        raise Http404("Document file is not available on disk.")

    as_download = request.GET.get("download") == "1" or not entry["viewable"]
    if disk_path is not None:
        stream = disk_path.open("rb")
    else:
        zpath, member = entry["zip_source"]
        with zipfile.ZipFile(zpath) as zf:
            stream = io.BytesIO(zf.read(member))

    resp = FileResponse(
        stream,
        as_attachment=as_download,
        filename=filename,
        content_type=entry["content_type"],
    )
    if not as_download:
        resp["Content-Disposition"] = f'inline; filename="{filename}"'
    return resp


@require_GET
def doc_extra_file(request: HttpRequest, filename: str) -> HttpResponse:
    # Restrict strictly to direct files inside APP_DOCS_DIR with allowed extensions
    if "/" in filename or "\\" in filename or filename.startswith("."):
        raise Http404("Invalid filename.")
    p = (APP_DOCS_DIR / filename).resolve()
    if p.parent != APP_DOCS_DIR.resolve() or not p.is_file():
        raise Http404("Document not found.")
    ext = p.suffix.lower()
    if ext not in EXTRA_DOC_TYPES:
        raise Http404("Unsupported document type.")
    content_type, _, viewable = EXTRA_DOC_TYPES[ext]
    as_download = request.GET.get("download") == "1" or not viewable
    resp = FileResponse(
        p.open("rb"),
        as_attachment=as_download,
        filename=p.name,
        content_type=content_type,
    )
    if not as_download:
        resp["Content-Disposition"] = f'inline; filename="{p.name}"'
    return resp


def simqke1_page(request: HttpRequest) -> HttpResponse:
    run_id = request.GET.get("run")
    initial_params = None
    if run_id:
        run_obj = SimulationRun.objects.filter(id=run_id, engine="simqke1").first()
        if run_obj:
            initial_params = json.dumps(run_obj.params_json)
    return render(
        request,
        "simulator/simqke1.html",
        {"initial_params_json": initial_params or "null"},
    )


def simqke2_page(request: HttpRequest) -> HttpResponse:
    run_id = request.GET.get("run")
    initial_params = None
    if run_id:
        run_obj = SimulationRun.objects.filter(id=run_id, engine="simqke2").first()
        if run_obj:
            initial_params = json.dumps(run_obj.params_json)
    return render(
        request,
        "simulator/simqke2.html",
        {"initial_params_json": initial_params or "null"},
    )


def _simqke1_config_from_payload(data: Dict[str, Any]) -> Simqke1Config:
    damps_raw = data.get("damping_ratios", [0.05])
    if isinstance(damps_raw, str):
        damps = [float(x) for x in damps_raw.replace(",", " ").split() if x.strip()]
    else:
        damps = [float(x) for x in damps_raw]

    return Simqke1Config(
        title=str(data.get("title") or "SIMQKE-1 Run")[:180],
        ts=float(data.get("ts", 0.02)),
        tl=float(data.get("tl", 3.0)),
        tmin=float(data.get("tmin", 0.0) or 0.0),
        tmax=float(data.get("tmax", 0.0) or 0.0),
        icase=int(data.get("icase", 2)),
        trise=float(data.get("trise", 2.0)),
        tlvl=float(data.get("tlvl", 15.0)),
        dur=float(data.get("dur", 20.0)),
        ao=float(data.get("ao", 0.0) or 0.0),
        alfao=float(data.get("alfao", 0.25) or 0.0),
        betao=float(data.get("betao", 0.75) or 0.0),
        ipow=int(data.get("ipow", 2) or 2),
        delt=float(data.get("delt", 0.01)),
        agmx=float(data.get("agmx", 1.0)),
        seed=int(data.get("seed", 1235)),
        damping_ratios=damps,
        ncycle=int(data.get("ncycle", 1)),
        npa=min(int(data.get("npa", 1)), 10),
        nkk=min(max(int(data.get("nkk", 120)), 10), 300),
        target_periods=[float(x) for x in data.get("target_periods", [])],
        target_values=[float(x) for x in data.get("target_values", [])],
        target_type=str(data.get("target_type", "sv")),
        unit_system=str(data.get("unit_system", "si")),
        apply_booth_fixes=bool(data.get("apply_booth_fixes", True)),
    )


@require_POST
def api_simqke1_run(request: HttpRequest) -> JsonResponse:
    try:
        payload = json.loads(request.body.decode("utf-8"))
        cfg = _simqke1_config_from_payload(payload)
        res = run_simqke1(cfg)
    except Exception as exc:
        return JsonResponse({"error": str(exc)}, status=400)

    first = res.motions[0]
    run_obj = None
    if payload.get("save_run", True):
        run_obj = SimulationRun.objects.create(
            engine="simqke1",
            title=cfg.title,
            params_json=payload,
            summary_json={
                "pga_g": round(first.pga_g, 4),
                "pgv": round(first.pgv, 4),
                "pgd": round(first.pgd, 4),
                "velocity_unit": res.velocity_unit,
                "displacement_unit": res.displacement_unit,
                "arias_m_s": round(first.arias_intensity, 4),
                "npa": len(res.motions),
                "ncycle": cfg.ncycle,
                "booth_fixes": cfg.apply_booth_fixes,
            },
        )

    return JsonResponse(
        {
            "run_id": run_obj.id if run_obj else None,
            "title": cfg.title,
            "velocity_unit": res.velocity_unit,
            "displacement_unit": res.displacement_unit,
            "damping_ratios": cfg.damping_ratios,
            "periods": res.periods.tolist(),
            "frequencies_hz": res.frequencies_hz.tolist(),
            "omega": res.omega.tolist(),
            "target_sv": res.target_sv.tolist() if res.target_sv is not None else None,
            "target_sa_g": res.target_sa_g.tolist() if res.target_sa_g is not None else None,
            "initial_gwk": res.initial_gwk.tolist(),
            "wcp": res.wcp,
            "qp": res.qp,
            "process_std_g": res.process_std_g,
            "motions": [
                {
                    "index": m.index,
                    "seed_used": m.seed_used,
                    "time": m.time.tolist(),
                    "acc_g": m.acc_g.tolist(),
                    "vel": m.vel.tolist(),
                    "disp": m.disp.tolist(),
                    "pga_g": m.pga_g,
                    "pgv": m.pgv,
                    "pgd": m.pgd,
                    "arias_intensity": m.arias_intensity,
                    "final_velocity": m.final_velocity,
                    "central_freq_rad": m.central_freq_rad,
                    "central_period_s": m.central_period_s,
                    "num_phase_angles": m.num_phase_angles,
                    "sv_calc": m.sv_calc.tolist(),
                    "sa_calc_g": m.sa_calc_g.tolist(),
                    "final_gwk": m.final_gwk.tolist(),
                    "cycle_errors_pct": m.cycle_errors_pct,
                }
                for m in res.motions
            ],
        }
    )


@require_GET
def api_simqke1_legacy_preset(request: HttpRequest) -> JsonResponse:
    dat_text = _read_text_from_disk_or_zip(
        LEGACY_SIMQKE1_DAT,
        APP_DOCS_DIR / "SIMQKE1.zip",
        "SIMQKE1/PCDOS/INPUT/SIMQKE.DAT",
    )
    if dat_text:
        cfg = parse_simqke1_dat(dat_text)
    else:
        cfg = Simqke1Config(apply_booth_fixes=False, unit_system="imperial")

    return JsonResponse(
        {
            "title": cfg.title,
            "ts": cfg.ts,
            "tl": cfg.tl,
            "tmin": cfg.tmin,
            "tmax": cfg.tmax,
            "icase": cfg.icase,
            "trise": cfg.trise,
            "tlvl": cfg.tlvl,
            "dur": cfg.dur,
            "ao": cfg.ao,
            "alfao": cfg.alfao,
            "betao": cfg.betao,
            "ipow": cfg.ipow,
            "delt": cfg.delt,
            "agmx": cfg.agmx,
            "seed": cfg.seed,
            "damping_ratios": cfg.damping_ratios,
            "ncycle": cfg.ncycle,
            "npa": cfg.npa,
            "nkk": cfg.nkk,
            "target_periods": cfg.target_periods,
            "target_values": cfg.target_values,
            "target_type": cfg.target_type,
            "unit_system": cfg.unit_system,
            "apply_booth_fixes": cfg.apply_booth_fixes,
        }
    )


@require_POST
def api_simqke1_import(request: HttpRequest) -> JsonResponse:
    """Import legacy SIMQKE .DAT, PEER .AT2, NGA-West2 .csv, or SGMD .xlsx into SIMQKE-1."""
    uploaded = request.FILES.get("file")
    if not uploaded:
        return JsonResponse({"error": "No file uploaded."}, status=400)

    fname = uploaded.name.lower()
    raw = uploaded.read()
    try:
        if fname.endswith(".dat"):
            cfg = parse_simqke1_dat(raw.decode("latin-1"))
            return JsonResponse(
                {
                    "kind": "simqke1_dat",
                    "params": {
                        "title": cfg.title,
                        "ts": cfg.ts,
                        "tl": cfg.tl,
                        "icase": cfg.icase,
                        "trise": cfg.trise,
                        "tlvl": cfg.tlvl,
                        "dur": cfg.dur,
                        "delt": cfg.delt,
                        "agmx": cfg.agmx,
                        "seed": cfg.seed,
                        "damping_ratios": cfg.damping_ratios,
                        "ncycle": cfg.ncycle,
                        "npa": cfg.npa,
                        "nkk": cfg.nkk,
                        "target_periods": cfg.target_periods,
                        "target_values": cfg.target_values,
                        "target_type": "sv",
                        "unit_system": "imperial",
                        "apply_booth_fixes": False,
                    },
                }
            )
        if fname.endswith((".at2", ".vt2", ".dt2", ".txt")):
            rec = parse_peer_at2(raw.decode("latin-1"))
            damping = float(request.POST.get("damping", 0.05))
            target = at2_to_simqke1_target(rec, damping=damping)
            return JsonResponse(
                {
                    "kind": "peer_at2",
                    "meta": {
                        "source": rec.source,
                        "event_station": rec.event_station,
                        "npts": rec.npts,
                        "dt": rec.dt,
                        "pga_g": target["pga_g"],
                        "duration_s": target["duration_s"],
                    },
                    "params": {
                        "title": target["title"],
                        "ts": 0.02,
                        "tl": 3.5,
                        "icase": 2,
                        "trise": round(min(2.0, target["duration_s"] * 0.15), 2),
                        "tlvl": round(min(target["duration_s"] * 0.7, max(4.0, target["duration_s"] - 3.0)), 2),
                        "dur": round(min(max(target["duration_s"], 5.0), 40.0), 2),
                        "delt": rec.dt,
                        "agmx": max(target["pga_g"], 0.05),
                        "damping_ratios": [damping],
                        "ncycle": 3,
                        "npa": 1,
                        "nkk": 120,
                        "target_periods": target["periods"],
                        "target_values": target["sa_g"],
                        "target_type": "sa_g",
                        "unit_system": "si",
                        "apply_booth_fixes": True,
                    },
                }
            )
        if fname.endswith(".csv"):
            parsed = parse_nga_west2_csv(raw.decode("utf-8-sig", errors="replace"))
            return JsonResponse({"kind": "spectrum_table", **parsed})
        if fname.endswith(".xlsx"):
            parsed = parse_sgmd_xlsx(raw)
            return JsonResponse({"kind": "spectrum_table", **parsed})
        return JsonResponse(
            {"error": "Unsupported file extension. Upload .DAT, .AT2, .CSV, or .XLSX."},
            status=400,
        )
    except Exception as exc:
        return JsonResponse({"error": f"Failed to parse {uploaded.name}: {exc}"}, status=400)


@require_POST
def api_simqke1_export(request: HttpRequest) -> HttpResponse:
    try:
        payload = json.loads(request.body.decode("utf-8"))
        fmt = str(payload.get("format", "csv")).lower()
        motion_idx = int(payload.get("motion_index", 0))
        cfg = _simqke1_config_from_payload(payload)
        res = run_simqke1(cfg)
        if fmt == "at2":
            content = export_simqke1_at2(res, motion_idx)
            resp = HttpResponse(content, content_type="text/plain; charset=utf-8")
            resp["Content-Disposition"] = f'attachment; filename="simqke1_r{motion_idx + 1}.AT2"'
            return resp
        content = export_simqke1_csv(res, motion_idx)
        resp = HttpResponse(content, content_type="text/csv; charset=utf-8")
        resp["Content-Disposition"] = f'attachment; filename="simqke1_r{motion_idx + 1}.csv"'
        return resp
    except Exception as exc:
        return JsonResponse({"error": str(exc)}, status=400)


# --------------------------- SIMQKE-II VIEWS ---------------------------------


def _default_simqke2_psd(subwindows: List[int]) -> List[Tuple[List[float], List[float]]]:
    """Smooth Kanai-Tajimi-like evolutionary PSD fallback (ramp, strong, coda)."""
    w = np.linspace(0.0, 180.0, 120)
    wg_hz = 15.0  # rad/s dominant frequency
    zg = 0.6
    # Kanai-Tajimi shape
    num = 1.0 + 4.0 * (zg ** 2) * (w / wg_hz) ** 2
    den = (1.0 - (w / wg_hz) ** 2) ** 2 + 4.0 * (zg ** 2) * (w / wg_hz) ** 2
    base = 0.004 * (num / np.maximum(den, 1e-6)) * np.exp(-0.015 * w)
    scales = [0.2, 1.0, 0.15] if len(subwindows) == 3 else [1.0] * len(subwindows)
    return [(w.tolist(), (base * s).tolist()) for s in scales[: len(subwindows)]]


def _simqke2_config_from_payload(data: Dict[str, Any]) -> Simqke2Config:
    coords_raw = data.get("coords", [[0, 0, 0], [10, 0, 0], [500, 0, 0]])
    coords = [(float(c[0]), float(c[1]), float(c[2])) for c in coords_raw]

    sw_raw = data.get("subwindow_sizes", [256, 1024, 2048])
    if isinstance(sw_raw, str):
        subwindows = [int(x) for x in sw_raw.replace(",", " ").split() if x.strip()]
    else:
        subwindows = [int(x) for x in sw_raw]

    params_raw = data.get("corr_params", [4084.1])
    if isinstance(params_raw, str):
        corr_params = [float(x) for x in params_raw.replace(",", " ").split() if x.strip()]
    else:
        corr_params = [float(x) for x in params_raw]

    known_raw = data.get("known_histories")
    known_histories = (
        [[float(v) for v in row] for row in known_raw] if known_raw else None
    )

    psd_raw = data.get("psd_windows")
    if psd_raw:
        psd_windows = [
            ([float(w) for w in win[0]], [float(g) for g in win[1]]) for win in psd_raw
        ]
    elif known_histories:
        psd_windows = []  # run_simqke2 auto-estimates from known_histories
    else:
        psd_windows = _default_simqke2_psd(subwindows)

    return Simqke2Config(
        title=str(data.get("title") or "SIMQKE-II Run")[:180],
        coords=coords,
        dt=float(data.get("dt", 0.008)),
        subwindow_sizes=subwindows,
        corr_func=str(data.get("corr_func", "exprw")),
        corr_params=corr_params,
        psd_windows=psd_windows,
        known_histories=known_histories,
        motion_type=str(data.get("motion_type", "acceleration")),
        seed=int(data.get("seed", 0) or 0),
    )


@require_POST
def api_simqke2_run(request: HttpRequest) -> JsonResponse:
    try:
        payload = json.loads(request.body.decode("utf-8"))
        cfg = _simqke2_config_from_payload(payload)
        res = run_simqke2(cfg)
    except Exception as exc:
        return JsonResponse({"error": str(exc)}, status=400)

    run_obj = None
    if payload.get("save_run", True):
        # Store lightweight copy in DB (avoid bloating SQLite with huge raw arrays if not needed)
        stored_params = {
            k: v for k, v in payload.items() if k not in ("known_histories", "psd_windows")
        }
        run_obj = SimulationRun.objects.create(
            engine="simqke2",
            title=cfg.title,
            params_json=stored_params,
            summary_json={
                "npt": res.npt,
                "nkp": res.nkp,
                "nts": res.nts,
                "dt": cfg.dt,
                "corr_func": cfg.corr_func,
                "seed_used": res.seed_used,
                "peak_station_1": round(res.pga_values[0], 4) if res.pga_values else 0.0,
                "unit": res.unit_label,
            },
        )

    # Also return correlation matrix between output stations in time domain
    corr_matrix = np.corrcoef(res.histories).tolist() if res.npt > 1 else [[1.0]]

    return JsonResponse(
        {
            "run_id": run_obj.id if run_obj else None,
            "title": cfg.title,
            "seed_used": res.seed_used,
            "npt": res.npt,
            "nkp": res.nkp,
            "nts": res.nts,
            "dt": cfg.dt,
            "unit_label": res.unit_label,
            "psd_unit_label": res.psd_unit_label,
            "time": res.time.tolist(),
            "histories": res.histories.tolist(),
            "coords": [list(c) for c in cfg.coords],
            "distances": res.distances.tolist(),
            "time_correlations": corr_matrix,
            "target_variances": res.target_variances,
            "variance_above_wmax_pct": res.variance_above_wmax_pct,
            "dw_list": res.dw_list,
            "nv": res.nv,
            "dv": res.dv,
            "pga_values": res.pga_values,
            "psd_windows": [
                {"omega": w, "g": g}
                for w, g in (
                    cfg.psd_windows
                    if cfg.psd_windows
                    else []
                )
            ],
        }
    )


@require_GET
def api_simqke2_legacy_preset(request: HttpRequest) -> JsonResponse:
    simqke2_zip = APP_DOCS_DIR / "SIMQKE2.zip"
    examp_text = _read_text_from_disk_or_zip(
        LEGACY_SIMQKE2_SAMPLES / "examp.dat",
        simqke2_zip,
        "simqke2.1/samples/examp.dat",
    )
    if examp_text:
        meta = parse_simqke2_dat(examp_text)
        sdf_text = _read_text_from_disk_or_zip(
            LEGACY_SIMQKE2_SAMPLES / meta["sdf_file"],
            simqke2_zip,
            f"simqke2.1/samples/{meta['sdf_file']}",
        )
        tym_text = _read_text_from_disk_or_zip(
            LEGACY_SIMQKE2_SAMPLES / meta["tym_file"],
            simqke2_zip,
            f"simqke2.1/samples/{meta['tym_file']}",
        )
        if sdf_text and tym_text:
            psd_windows, mtype = parse_simqke2_sdf(sdf_text)
            _, known_hist, _, _ = parse_simqke2_tym(tym_text)
            return JsonResponse(
                {
                    "title": meta["title"],
                    "coords": [list(c) for c in meta["coords"]],
                    "dt": meta["dt"],
                    "subwindow_sizes": meta["subwindow_sizes"],
                    "corr_func": meta["corr_func"],
                    "corr_params": meta["corr_params"],
                    "motion_type": mtype,
                    "seed": 6459,
                    "known_histories": known_hist.tolist(),
                    "psd_windows": [[w, g] for w, g in psd_windows],
                }
            )

    sub = [256, 512, 512]
    return JsonResponse(
        {
            "title": "Unconditioned 3-Station Spatial Field",
            "coords": [[0.0, 0.0, 0.0], [25.0, 0.0, 0.0], [250.0, 0.0, 0.0]],
            "dt": 0.01,
            "subwindow_sizes": sub,
            "corr_func": "exprw",
            "corr_params": [3000.0],
            "motion_type": "acceleration",
            "seed": 1234,
            "known_histories": None,
            "psd_windows": [[w, g] for w, g in _default_simqke2_psd(sub)],
        }
    )


@require_POST
def api_simqke2_import(request: HttpRequest) -> JsonResponse:
    """Import PEER .AT2 (SGMD / NGA-West2), legacy .tym, or legacy .sdf into SIMQKE-II."""
    uploaded = request.FILES.get("file")
    if not uploaded:
        return JsonResponse({"error": "No file uploaded."}, status=400)

    fname = uploaded.name.lower()
    text = uploaded.read().decode("latin-1")
    try:
        if fname.endswith((".at2", ".vt2", ".dt2", ".txt")):
            rec = parse_peer_at2(text)
            cond = at2_to_simqke2_conditioning(rec)
            return JsonResponse(
                {
                    "kind": "peer_at2_conditioning",
                    "meta": {
                        "source": rec.source,
                        "event_station": rec.event_station,
                        "npts": rec.npts,
                        "dt": rec.dt,
                        "pga_m_s2": cond["pga_m_s2"],
                    },
                    "params": {
                        "title": cond["title"],
                        "dt": cond["dt"],
                        "subwindow_sizes": cond["subwindow_sizes"],
                        "known_histories": [cond["known_history"]],
                        "psd_windows": [[w, g] for w, g in cond["psd_windows"]],
                        "coords": [
                            [0.0, 0.0, 0.0],
                            [20.0, 0.0, 0.0],
                            [200.0, 0.0, 0.0],
                        ],
                    },
                }
            )
        if fname.endswith(".tym"):
            times, hist, coords, unit_str = parse_simqke2_tym(text)
            dt = float(times[1] - times[0]) if len(times) > 1 else 0.01
            return JsonResponse(
                {
                    "kind": "simqke2_tym",
                    "dt": dt,
                    "nts": hist.shape[1],
                    "nkp": hist.shape[0],
                    "coords": [list(c) for c in coords],
                    "known_histories": hist.tolist(),
                    "unit": unit_str,
                }
            )
        if fname.endswith(".sdf"):
            psd_windows, mtype = parse_simqke2_sdf(text)
            return JsonResponse(
                {
                    "kind": "simqke2_sdf",
                    "motion_type": mtype,
                    "psd_windows": [[w, g] for w, g in psd_windows],
                }
            )
        return JsonResponse(
            {"error": "Unsupported file. Upload PEER .AT2, SIMQKE-II .tym, or .sdf."},
            status=400,
        )
    except Exception as exc:
        return JsonResponse({"error": f"Failed to parse {uploaded.name}: {exc}"}, status=400)


@require_POST
def api_simqke2_export(request: HttpRequest) -> HttpResponse:
    try:
        payload = json.loads(request.body.decode("utf-8"))
        fmt = str(payload.get("format", "csv")).lower()
        cfg = _simqke2_config_from_payload(payload)
        res = run_simqke2(cfg)
        if fmt == "tym":
            content = export_simqke2_tym(res)
            resp = HttpResponse(content, content_type="text/plain; charset=utf-8")
            resp["Content-Disposition"] = 'attachment; filename="simqke2_output.tym"'
            return resp
        content = export_simqke2_csv(res)
        resp = HttpResponse(content, content_type="text/csv; charset=utf-8")
        resp["Content-Disposition"] = 'attachment; filename="simqke2_output.csv"'
        return resp
    except Exception as exc:
        return JsonResponse({"error": str(exc)}, status=400)


@require_http_methods(["GET", "DELETE"])
def api_run_detail(request: HttpRequest, run_id: int) -> JsonResponse:
    run_obj = get_object_or_404(SimulationRun, id=run_id)
    if request.method == "DELETE":
        run_obj.delete()
        return JsonResponse({"deleted": run_id})
    return JsonResponse(
        {
            "id": run_obj.id,
            "engine": run_obj.engine,
            "title": run_obj.title,
            "created_at": run_obj.created_at.isoformat(),
            "params": run_obj.params_json,
            "summary": run_obj.summary_json,
        }
    )
