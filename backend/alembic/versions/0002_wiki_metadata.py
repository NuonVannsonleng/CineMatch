"""provenance for Wikipedia/Wikidata metadata

Revision ID: 0002_wiki_metadata
Revises: 0001_initial
Create Date: 2026-12-11
"""
import sqlalchemy as sa
from alembic import op

revision = "0002_wiki_metadata"
down_revision = "0001_initial"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("movies") as b:
        b.add_column(sa.Column("wikidata_id", sa.String(16), nullable=True))
        b.add_column(sa.Column("wiki_title", sa.String(300), nullable=True))
        b.add_column(sa.Column("overview_source", sa.String(20), nullable=True))
        b.add_column(sa.Column("poster_source", sa.String(20), nullable=True))
        b.add_column(sa.Column("box_office_usd", sa.Float, nullable=True))
        b.create_index("ix_movies_wikidata_id", ["wikidata_id"], unique=True)


def downgrade() -> None:
    with op.batch_alter_table("movies") as b:
        b.drop_index("ix_movies_wikidata_id")
        for c in ("box_office_usd", "poster_source", "overview_source", "wiki_title", "wikidata_id"):
            b.drop_column(c)
