# SIMQKE Web Studio (SIMQKE-1 & SIMQKE-II v2.1)

A modernized, pure-Python + Django web application implementing both **SIMQKE-1** (MIT 1976 / Blake 1988) and **SIMQKE-II v2.1** (Princeton / Dalhousie / UNAM 1997–1999). Runs locally on **macOS and Windows** with zero Fortran compiler required, and is ready to deploy as a web service later.

## Features
- **SIMQKE-1 Studio:** Single-point response-spectrum-compatible synthetic earthquake generation, exact Nigam–Jennings response spectra, optional **Edmund Booth (1999) bug fixes** (exact zero final velocity, normalized envelopes, independent multi-record RNG), SI/Imperial units, and CSV / PEER `.AT2` export.
- **SIMQKE-II Studio:** Multi-point 3D spatially correlated, evolutionary (power-of-2 subwindow) ground-motion simulation with optional **BLUE conditioning** on known station time histories, `exprw` & `alnrw` correlation models, and CSV / `.tym` export.
- **PEER NGA-West2 & SGMD Importers:** Import `.AT2` time series (for SIMQKE-1 target extraction or SIMQKE-II station conditioning with automatic Welch evolutionary PSD estimation), NGA-West2 `_SearchResults.csv`, SGMD `.xlsx` flatfiles, and legacy `.DAT` / `.sdf` / `.tym` files.
- **Saved Run History:** Local SQLite database stores recent runs for easy reloading.

## Quick Start (macOS & Windows)

### macOS / Linux
```bash
source ~/Documents/project_simqke/simqke_venv3.12/bin/activate
cd ~/Documents/project_simqke/simqke_app
python run_local.py
```

### Windows (PowerShell)
```powershell
cd simqke_app
python -m venv ..\simqke_venv3.12
..\simqke_venv3.12\Scripts\Activate.ps1
pip install -r requirements.txt
python run_local.py
```

`run_local.py` automatically prepares the local SQLite database, starts the server at `http://127.0.0.1:8000`, and opens your browser.

## Running Tests
```bash
source ~/Documents/project_simqke/simqke_venv3.12/bin/activate
cd ~/Documents/project_simqke/simqke_app
pytest -v
python manage.py test tests.test_django_views -v 2
```
