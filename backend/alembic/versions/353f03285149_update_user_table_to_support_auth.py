"""update user table to support auth

Revision ID: 353f03285149
Revises: e234832be80e
Create Date: 2026-10-04 16:16:11.756236

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = '353f03285149'
down_revision: Union[str, Sequence[str], None] = 'e234832be80e'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column('users', sa.Column('password_hash', sa.String(length=255), nullable=True))


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column('users', 'password_hash')
