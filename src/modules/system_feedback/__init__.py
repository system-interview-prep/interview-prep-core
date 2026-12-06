"""Candidate feedback about system outputs and experience."""

from src.core.module import AppModule
from src.modules.system_feedback.router import router


def build_module() -> AppModule:
    return AppModule(name="system_feedback", router=router)
