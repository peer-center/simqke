#!/usr/bin/env python
"""Cross-platform local launcher for SIMQKE Studio (macOS & Windows)."""
import os
from pathlib import Path
import sys
import threading
import time
import webbrowser

APP_DIR = str(Path(__file__).resolve().parent)
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)


def _open_browser(url: str) -> None:
    time.sleep(1.2)
    webbrowser.open(url)


def main() -> None:
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "simqke_site.settings")
    import django
    django.setup()
    from django.core.management import call_command

    port = os.environ.get("SIMQKE_PORT", "8000")
    host = os.environ.get("SIMQKE_HOST", "127.0.0.1")
    url = f"http://{host}:{port}"

    print("Preparing local SQLite database...")
    call_command("migrate", interactive=False, verbosity=0)

    if "--no-browser" not in sys.argv:
        threading.Thread(target=_open_browser, args=(url,), daemon=True).start()

    print(f"Starting SIMQKE Web Studio at {url} (Press Ctrl+C to stop)")
    call_command("runserver", f"{host}:{port}", use_reloader=False)


if __name__ == "__main__":
    main()
