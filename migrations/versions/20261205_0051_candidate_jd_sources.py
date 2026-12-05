"""Store private candidate JD source files."""

import sqlalchemy as sa
from alembic import op

revision = "20261205_0051"
down_revision = "20261130_0050"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("job_descriptions", sa.Column("candidate_source", sa.LargeBinary()))
    op.create_index(
        "ix_candidate_jd_owner_created",
        "job_descriptions",
        ["owner_user_id", "created_at", "id"],
        postgresql_where=sa.text("item_type = 'CANDIDATE_JD'"),
    )


def downgrade():
    op.drop_index("ix_candidate_jd_owner_created", table_name="job_descriptions")
    op.drop_column("job_descriptions", "candidate_source")
