import sqlalchemy as sa
from alembic import op

revision = "0001_collection"
down_revision = None


def upgrade() -> None:
    op.create_table(
        "channels",
        sa.Column("id", sa.Integer(), autoincrement=False, nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_table(
        "runs",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("seed_input", sa.String(), nullable=False),
        sa.Column("post_limit", sa.Integer(), nullable=False),
        sa.Column(
            "status",
            sa.Enum(
                "RUNNING",
                "INTERRUPTED",
                "COMPLETED",
                "PARTIAL",
                "FAILED",
                name="runstatus",
            ),
            nullable=False,
        ),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.CheckConstraint("post_limit > 0"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_table(
        "channel_snapshots",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("run_id", sa.Uuid(), nullable=False),
        sa.Column("channel_id", sa.Integer(), nullable=False),
        sa.Column("observed_at", sa.DateTime(), nullable=False),
        sa.Column("title", sa.String(), nullable=False),
        sa.Column("username", sa.String(), nullable=True),
        sa.Column("description", sa.String(), nullable=True),
        sa.Column("subscribers", sa.Integer(), nullable=True),
        sa.ForeignKeyConstraint(
            ["channel_id"],
            ["channels.id"],
        ),
        sa.ForeignKeyConstraint(
            ["run_id"],
            ["runs.id"],
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("run_id", "channel_id"),
    )
    op.create_table(
        "run_steps",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("run_id", sa.Uuid(), nullable=False),
        sa.Column("role", sa.Enum("SEED", "SELECTED", name="steprole"), nullable=False),
        sa.Column("target", sa.String(), nullable=False),
        sa.Column("resolved_channel_id", sa.Integer(), nullable=True),
        sa.Column(
            "status",
            sa.Enum("PENDING", "RUNNING", "COMPLETED", "FAILED", name="stepstatus"),
            nullable=False,
        ),
        sa.Column("attempt_count", sa.Integer(), nullable=False),
        sa.Column("started_at", sa.DateTime(), nullable=True),
        sa.Column("finished_at", sa.DateTime(), nullable=True),
        sa.Column("error_code", sa.String(), nullable=True),
        sa.Column("retry_after_utc", sa.DateTime(), nullable=True),
        sa.CheckConstraint("status != 'COMPLETED' OR resolved_channel_id IS NOT NULL"),
        sa.CheckConstraint("attempt_count >= 0"),
        sa.ForeignKeyConstraint(
            ["resolved_channel_id"],
            ["channels.id"],
        ),
        sa.ForeignKeyConstraint(
            ["run_id"],
            ["runs.id"],
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("run_id", "role", "target"),
    )
    op.create_table(
        "post_snapshots",
        sa.Column("channel_snapshot_id", sa.Integer(), nullable=False),
        sa.Column("first_message_id", sa.Integer(), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("grouped_id", sa.Integer(), nullable=True),
        sa.ForeignKeyConstraint(
            ["channel_snapshot_id"],
            ["channel_snapshots.id"],
        ),
        sa.PrimaryKeyConstraint("channel_snapshot_id", "first_message_id"),
        sa.UniqueConstraint("channel_snapshot_id", "grouped_id"),
    )
    op.create_table(
        "message_snapshots",
        sa.Column("channel_snapshot_id", sa.Integer(), nullable=False),
        sa.Column("message_id", sa.Integer(), nullable=False),
        sa.Column("first_message_id", sa.Integer(), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("published_at", sa.DateTime(), nullable=False),
        sa.Column("text", sa.String(), nullable=True),
        sa.Column("views", sa.Integer(), nullable=True),
        sa.Column("forwards", sa.Integer(), nullable=True),
        sa.Column("is_forwarded", sa.Boolean(), nullable=False),
        sa.Column("forward_channel_id", sa.Integer(), nullable=True),
        sa.Column("forward_name", sa.String(), nullable=True),
        sa.Column("entities", sa.JSON(), nullable=False),
        sa.ForeignKeyConstraint(
            ["channel_snapshot_id", "first_message_id"],
            ["post_snapshots.channel_snapshot_id", "post_snapshots.first_message_id"],
        ),
        sa.PrimaryKeyConstraint("channel_snapshot_id", "message_id"),
    )


def downgrade() -> None:
    op.drop_table("message_snapshots")
    op.drop_table("post_snapshots")
    op.drop_table("run_steps")
    op.drop_table("channel_snapshots")
    op.drop_table("runs")
    op.drop_table("channels")
