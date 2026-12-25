import sqlalchemy as sa
from alembic import op

revision = "0003_llm"
down_revision = "0002_telegram"


def upgrade() -> None:
    op.add_column(
        "runs",
        sa.Column(
            "llm_request_limit",
            sa.Integer(),
            sa.CheckConstraint("llm_request_limit > 0"),
            nullable=False,
            server_default="40",
        ),
    )
    op.add_column(
        "runs",
        sa.Column(
            "llm_requests_used",
            sa.Integer(),
            sa.CheckConstraint("llm_requests_used BETWEEN 0 AND llm_request_limit"),
            nullable=False,
            server_default="0",
        ),
    )


def downgrade() -> None:
    op.drop_column("runs", "llm_requests_used")
    op.drop_column("runs", "llm_request_limit")
