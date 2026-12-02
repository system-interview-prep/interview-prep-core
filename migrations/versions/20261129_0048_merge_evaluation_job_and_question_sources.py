"""Merge the evaluation-job and question-source migration branches.

Revision ID: 20261129_0048
Revises: 20261128_0047, 20261129_0047
"""

from collections.abc import Sequence

revision: str = "20261129_0048"
down_revision: str | Sequence[str] | None = ("20261128_0047", "20261129_0047")
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
