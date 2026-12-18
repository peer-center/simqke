from django.contrib import admin
from .models import SimulationRun


@admin.register(SimulationRun)
class SimulationRunAdmin(admin.ModelAdmin):
    list_display = ("id", "engine", "title", "created_at")
    list_filter = ("engine",)
    search_fields = ("title",)
