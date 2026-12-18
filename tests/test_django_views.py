"""End-to-end Django tests for SIMQKE Web Studio pages, APIs, importers, and exports."""
import json
import os

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "simqke_site.settings")

import django

django.setup()

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import Client, TestCase
import numpy as np

from simulator.models import SimulationRun


class SimqkeWebStudioTests(TestCase):
    def setUp(self):
        self.client = Client()

    def test_pages_render_ok(self):
        for path in ["/", "/simqke1/", "/simqke2/", "/docs/"]:
            resp = self.client.get(path)
            self.assertEqual(resp.status_code, 200)

    def test_documentation_files_served(self):
        for slug, expected_ct in [
            ("install-guide", "application/pdf"),
            ("user-guide", "application/pdf"),
            ("simqke1-manual", "application/pdf"),
            ("simqke1-bug-rpt", "text/plain; charset=utf-8"),
            ("simqke2-v21-manual", "application/pdf"),
        ]:
            resp = self.client.get(f"/docs/file/{slug}/")
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp["Content-Type"], expected_ct)
            self.assertIn("inline", resp["Content-Disposition"])
            resp.close()

        dl_resp = self.client.get("/docs/file/user-guide/?download=1")
        self.assertEqual(dl_resp.status_code, 200)
        self.assertIn("attachment", dl_resp["Content-Disposition"])
        dl_resp.close()

        for zip_slug in ("simqke1-archive-zip", "simqke2-archive-zip"):
            zresp = self.client.get(f"/docs/file/{zip_slug}/?download=1")
            self.assertEqual(zresp.status_code, 200)
            self.assertEqual(zresp["Content-Type"], "application/zip")
            self.assertIn("attachment", zresp["Content-Disposition"])
            zresp.close()

        missing = self.client.get("/docs/file/does-not-exist/")
        self.assertEqual(missing.status_code, 404)

    def test_simqke1_legacy_preset_run_and_export(self):
        preset_resp = self.client.get("/api/simqke1/preset/legacy/")
        self.assertEqual(preset_resp.status_code, 200)
        preset = preset_resp.json()
        # Keep fast for test
        preset["nkk"] = 40

        run_resp = self.client.post(
            "/api/simqke1/run/",
            data=json.dumps(preset),
            content_type="application/json",
        )
        self.assertEqual(run_resp.status_code, 200)
        body = run_resp.json()
        self.assertIsNotNone(body["run_id"])
        self.assertEqual(SimulationRun.objects.filter(engine="simqke1").count(), 1)
        self.assertAlmostEqual(body["motions"][0]["pga_g"], 1.0, places=2)

        # Export CSV and PEER AT2
        csv_resp = self.client.post(
            "/api/simqke1/export/",
            data=json.dumps({**preset, "format": "csv"}),
            content_type="application/json",
        )
        self.assertEqual(csv_resp.status_code, 200)
        self.assertIn("time_s,acc_g", csv_resp.content.decode("utf-8"))

        at2_resp = self.client.post(
            "/api/simqke1/export/",
            data=json.dumps({**preset, "format": "at2"}),
            content_type="application/json",
        )
        self.assertEqual(at2_resp.status_code, 200)
        self.assertIn("NPTS=", at2_resp.content.decode("utf-8"))

    def test_simqke2_legacy_preset_run_and_export(self):
        preset_resp = self.client.get("/api/simqke2/preset/legacy/")
        self.assertEqual(preset_resp.status_code, 200)
        preset = preset_resp.json()

        run_resp = self.client.post(
            "/api/simqke2/run/",
            data=json.dumps(preset),
            content_type="application/json",
        )
        self.assertEqual(run_resp.status_code, 200)
        body = run_resp.json()
        self.assertEqual(body["npt"], 3)
        self.assertEqual(body["nkp"], 1)
        self.assertGreater(body["time_correlations"][0][1], 0.85)
        self.assertEqual(SimulationRun.objects.filter(engine="simqke2").count(), 1)

        tym_resp = self.client.post(
            "/api/simqke2/export/",
            data=json.dumps({**preset, "format": "tym"}),
            content_type="application/json",
        )
        self.assertEqual(tym_resp.status_code, 200)
        self.assertIn("3328 3 1", tym_resp.content.decode("utf-8"))

    def test_peer_at2_upload_for_simqke1_and_simqke2(self):
        t = np.arange(512) * 0.01
        acc_g = 0.25 * np.sin(2.0 * np.pi * 2.5 * t) * np.exp(-0.5 * t)
        lines = [
            "PEER NGA STRONG MOTION DATABASE RECORD",
            "TEST EVENT, STATION 01, 090",
            "ACCELERATION TIME SERIES IN UNITS OF G",
            "NPTS= 512, DT= 0.0100 SEC,",
        ]
        for i in range(0, len(acc_g), 5):
            lines.append("".join(f"{v:14.6e}" for v in acc_g[i : i + 5]))
        at2_bytes = ("\n".join(lines) + "\n").encode("utf-8")

        f1 = SimpleUploadedFile("sample.AT2", at2_bytes, content_type="text/plain")
        r1 = self.client.post("/api/simqke1/import/", {"file": f1})
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r1.json()["kind"], "peer_at2")

        f2 = SimpleUploadedFile("sample.AT2", at2_bytes, content_type="text/plain")
        r2 = self.client.post("/api/simqke2/import/", {"file": f2})
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(r2.json()["kind"], "peer_at2_conditioning")
