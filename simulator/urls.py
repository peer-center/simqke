from django.urls import path
from . import views

urlpatterns = [
    path("", views.index, name="index"),
    path("simqke1/", views.simqke1_page, name="simqke1_page"),
    path("simqke2/", views.simqke2_page, name="simqke2_page"),
    path("docs/", views.docs_page, name="docs_page"),
    path("docs/file/<slug:doc_slug>/", views.doc_file, name="doc_file"),
    path("docs/extra/<str:filename>/", views.doc_extra_file, name="doc_extra_file"),
    # SIMQKE-1 APIs
    path("api/simqke1/run/", views.api_simqke1_run, name="api_simqke1_run"),
    path("api/simqke1/import/", views.api_simqke1_import, name="api_simqke1_import"),
    path("api/simqke1/preset/legacy/", views.api_simqke1_legacy_preset, name="api_simqke1_legacy_preset"),
    path("api/simqke1/export/", views.api_simqke1_export, name="api_simqke1_export"),
    # SIMQKE-II APIs
    path("api/simqke2/run/", views.api_simqke2_run, name="api_simqke2_run"),
    path("api/simqke2/import/", views.api_simqke2_import, name="api_simqke2_import"),
    path("api/simqke2/preset/legacy/", views.api_simqke2_legacy_preset, name="api_simqke2_legacy_preset"),
    path("api/simqke2/export/", views.api_simqke2_export, name="api_simqke2_export"),
    # Saved run history
    path("api/runs/<int:run_id>/", views.api_run_detail, name="api_run_detail"),
]
