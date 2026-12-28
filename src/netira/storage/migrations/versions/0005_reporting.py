import sqlalchemy as sa
from alembic import op

revision = "0005_reporting"
down_revision = "0004_analysis"


def upgrade() -> None:
    status = sa.Enum("PENDING", "RUNNING", "COMPLETED", "FAILED", name="stepstatus")
    op.create_table(
        "report_synthesis",
        sa.Column("run_id", sa.Uuid(), sa.ForeignKey("runs.id"), primary_key=True),
        sa.Column("input_hash", sa.String(), nullable=False),
        sa.Column("status", status, nullable=False),
        sa.Column("error_code", sa.String()),
        sa.Column("observations", sa.JSON()),
        sa.Column("bindings", sa.JSON(), nullable=False),
    )
    op.create_table(
        "report_translations",
        sa.Column("run_id", sa.Uuid(), sa.ForeignKey("runs.id"), primary_key=True),
        sa.Column("language", sa.String(), primary_key=True),
        sa.Column("input_hash", sa.String(), primary_key=True),
        sa.Column("fields", sa.JSON(), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("report_translations")
    op.drop_table("report_synthesis")
