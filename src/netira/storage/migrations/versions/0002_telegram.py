import sqlalchemy as sa
from alembic import op

revision = "0002_telegram"
down_revision = "0001_collection"


def upgrade() -> None:
    # Inline checks let SQLite add columns without rebuilding the referenced runs table
    op.add_column(
        "runs",
        sa.Column(
            "telegram_request_limit",
            sa.Integer(),
            sa.CheckConstraint("telegram_request_limit > 0"),
            nullable=False,
            server_default="60",
        ),
    )
    op.add_column(
        "runs",
        sa.Column(
            "telegram_requests_used",
            sa.Integer(),
            sa.CheckConstraint(
                "telegram_requests_used BETWEEN 0 AND telegram_request_limit"
            ),
            nullable=False,
            server_default="0",
        ),
    )
    op.add_column("message_snapshots", sa.Column("poll", sa.JSON(), nullable=True))
    op.create_table(
        "telegram_cooldowns",
        sa.Column("session_id", sa.String(), nullable=False),
        sa.Column("method", sa.String(), nullable=False),
        sa.Column("retry_after_utc", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("session_id", "method"),
    )


def downgrade() -> None:
    op.drop_table("telegram_cooldowns")
    op.drop_column("message_snapshots", "poll")
    op.drop_column("runs", "telegram_requests_used")
    op.drop_column("runs", "telegram_request_limit")
