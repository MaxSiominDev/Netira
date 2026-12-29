import sqlalchemy as sa
from alembic import op

revision = "0006_forward_origin"
down_revision = "0005_reporting"


def upgrade() -> None:
    op.add_column("message_snapshots", sa.Column("forward_message_id", sa.Integer()))
    op.add_column("message_snapshots", sa.Column("forward_published_at", sa.DateTime()))


def downgrade() -> None:
    op.drop_column("message_snapshots", "forward_published_at")
    op.drop_column("message_snapshots", "forward_message_id")
