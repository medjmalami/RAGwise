"""add conversation summary

Revision ID: 65b4d9f5bdd0
Revises: 353f03285149
Create Date: 2026-10-23 11:10:13.362927

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = '65b4d9f5bdd0'
down_revision: Union[str, Sequence[str], None] = '353f03285149'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column('conversations', sa.Column('summary', sa.Text(), nullable=True))
    op.add_column('conversations', sa.Column('summary_upto_message_id', sa.Integer(), nullable=True))


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column('conversations', 'summary_upto_message_id')
    op.drop_column('conversations', 'summary')
