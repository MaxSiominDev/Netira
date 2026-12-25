import sqlalchemy as sa
from alembic import op

revision = "0004_analysis"
down_revision = "0003_llm"


def upgrade() -> None:
    op.add_column("message_snapshots", sa.Column("media_type", sa.String()))
    op.execute(
        "UPDATE message_snapshots SET media_type = 'poll' "
        "WHERE poll IS NOT NULL AND poll != 'null'"
    )
    op.create_table(
        "analysis_configs",
        sa.Column("run_id", sa.Uuid(), sa.ForeignKey("runs.id"), primary_key=True),
        sa.Column("config", sa.JSON(), nullable=False),
    )
    status = sa.Enum("PENDING", "RUNNING", "COMPLETED", "FAILED", name="stepstatus")
    op.create_table(
        "channel_selections",
        sa.Column("run_id", sa.Uuid(), sa.ForeignKey("runs.id"), primary_key=True),
        sa.Column("status", status, nullable=False),
        sa.Column("error_code", sa.String()),
        sa.Column("result", sa.JSON()),
    )
    op.create_table(
        "channel_profiles",
        sa.Column(
            "channel_snapshot_id",
            sa.Integer(),
            sa.ForeignKey("channel_snapshots.id"),
            primary_key=True,
        ),
        sa.Column("status", status, nullable=False),
        sa.Column("error_code", sa.String()),
        sa.Column("result", sa.JSON()),
    )
    op.create_table(
        "classification_batches",
        sa.Column(
            "channel_snapshot_id",
            sa.Integer(),
            sa.ForeignKey("channel_snapshots.id"),
            primary_key=True,
        ),
        sa.Column("number", sa.Integer(), primary_key=True),
        sa.Column("post_ids", sa.JSON(), nullable=False),
        sa.Column("status", status, nullable=False),
        sa.Column("error_code", sa.String()),
    )
    op.create_table(
        "post_classifications",
        sa.Column("channel_snapshot_id", sa.Integer(), primary_key=True),
        sa.Column("first_message_id", sa.Integer(), primary_key=True),
        sa.Column("batch_number", sa.Integer(), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.ForeignKeyConstraint(
            ["channel_snapshot_id", "first_message_id"],
            ["post_snapshots.channel_snapshot_id", "post_snapshots.first_message_id"],
        ),
        sa.ForeignKeyConstraint(
            ["channel_snapshot_id", "batch_number"],
            [
                "classification_batches.channel_snapshot_id",
                "classification_batches.number",
            ],
        ),
    )
    op.create_table(
        "post_findings",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("channel_snapshot_id", sa.Integer(), nullable=False),
        sa.Column("first_message_id", sa.Integer(), nullable=False),
        sa.Column("category_id", sa.String(), nullable=False),
        sa.Column("stance", sa.String()),
        sa.Column("rationale", sa.String(), nullable=False),
        sa.ForeignKeyConstraint(
            ["channel_snapshot_id", "first_message_id"],
            [
                "post_classifications.channel_snapshot_id",
                "post_classifications.first_message_id",
            ],
        ),
    )
    op.create_table(
        "finding_evidence",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "finding_id",
            sa.Integer(),
            sa.ForeignKey("post_findings.id"),
            nullable=False,
        ),
        sa.Column("source_id", sa.String(), nullable=False),
        sa.Column("quote", sa.String(), nullable=False),
        sa.Column("language", sa.String(), nullable=False),
        sa.Column("translation", sa.String()),
    )


def downgrade() -> None:
    op.drop_table("finding_evidence")
    op.drop_table("post_findings")
    op.drop_table("post_classifications")
    op.drop_table("classification_batches")
    op.drop_table("channel_profiles")
    op.drop_table("channel_selections")
    op.drop_table("analysis_configs")
    op.drop_column("message_snapshots", "media_type")
