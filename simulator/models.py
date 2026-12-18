from django.db import models


class SimulationRun(models.Model):
    ENGINE_CHOICES = [
        ("simqke1", "SIMQKE-1"),
        ("simqke2", "SIMQKE-II"),
    ]

    engine = models.CharField(max_length=16, choices=ENGINE_CHOICES)
    title = models.CharField(max_length=200)
    created_at = models.DateTimeField(auto_now_add=True)
    params_json = models.JSONField(default=dict)
    summary_json = models.JSONField(default=dict)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return f"[{self.get_engine_display()}] {self.title} ({self.created_at:%Y-%m-%d %H:%M})"
