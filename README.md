# SIMQKE Web Studio (SIMQKE-1 & SIMQKE-II v2.1)

A self-contained, modernized pure-Python + Django web application implementing both **SIMQKE-1** (MIT 1976 / Blake 1988) and **SIMQKE-II v2.1** (Princeton / Dalhousie / UNAM 1997–1999). Runs locally on **macOS and Windows** with zero Fortran compiler required, and is ready to deploy as a web service.

## Features
- **SIMQKE-1 Studio:** Single-point response-spectrum-compatible synthetic earthquake generation, exact Nigam–Jennings response spectra, optional **Edmund Booth (1999) bug fixes** (exact zero final velocity, normalized envelopes, independent multi-record RNG), SI/Imperial units, and CSV / PEER `.AT2` export.
- **SIMQKE-II Studio:** Multi-point 3D spatially correlated, evolutionary (power-of-2 subwindow) ground-motion simulation with optional **BLUE conditioning** on known station time histories, `exprw` & `alnrw` correlation models, and CSV / `.tym` export.
- **PEER NGA-West2 & SGMD Importers:** Import `.AT2` time series (for SIMQKE-1 target extraction or SIMQKE-II station conditioning with automatic Welch evolutionary PSD estimation), NGA-West2 `_SearchResults.csv`, SGMD `.xlsx` flatfiles, and legacy `.DAT` / `.sdf` / `.tym` files.
- **Built-in Documentation Center (`/docs/`):** Includes modern PDF guides, original MIT & Princeton manuals, Booth errata, and downloadable legacy Fortran archives.
- **Saved Run History:** Local SQLite database stores recent runs for easy reloading.

## Clone & Quick Start

### macOS / Linux
```bash
git clone https://github.com/peer-center/simqke.git
cd simqke
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python manage.py migrate
python manage.py runserver   # or: python run_local.py
```

### Windows (PowerShell)
```powershell
git clone https://github.com/peer-center/simqke.git
cd simqke
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python manage.py migrate
python manage.py runserver   # or: python run_local.py
```

Then open **http://127.0.0.1:8000** in your browser. (`run_local.py` runs migrations and opens the browser automatically.)

## Running Tests
```bash
pytest -v
python manage.py test tests.test_django_views -v 2
```

## Documentation
See [`docs/SIMQKE_Installation_and_Setup_Guide.pdf`](docs/SIMQKE_Installation_and_Setup_Guide.pdf) and [`docs/SIMQKE_User_Guide.pdf`](docs/SIMQKE_User_Guide.pdf), or click **Documentation** in the top navigation bar while running the app.
