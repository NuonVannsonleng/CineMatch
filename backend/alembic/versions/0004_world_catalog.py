"""indexes for the world film catalog (hundreds of thousands of titles)

Revision ID: 0004_world_catalog
Revises: 0003_credits_series
Create Date: 2026-12-28
"""
from alembic import op

revision = "0004_world_catalog"
down_revision = "0003_credits_series"
branch_labels = None
depends_on = None

INDEXES = {
    "ix_movies_source": ["source"],
    "ix_movies_release_date": ["release_date"],
    "ix_movies_wiki_sitelinks": ["wiki_sitelinks"],
    "ix_movies_ml_rating_count": ["ml_rating_count"],
    "ix_movies_search": ["title", "alt_title", "director"],  # covers text search
}


def upgrade() -> None:
    for name, cols in INDEXES.items():
        op.create_index(name, "movies", cols)


def downgrade() -> None:
    for name in INDEXES:
        op.drop_index(name, table_name="movies")
