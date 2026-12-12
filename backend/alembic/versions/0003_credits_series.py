"""cast & crew credits, TV series (Asian dramas), favourite people

Revision ID: 0003_credits_series
Revises: 0002_wiki_metadata
Create Date: 2026-12-11
"""
import sqlalchemy as sa
from alembic import op

revision = "0003_credits_series"
down_revision = "0002_wiki_metadata"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("movies") as b:
        b.add_column(sa.Column("kind", sa.String(10), nullable=False, server_default="movie"))
        b.add_column(sa.Column("country", sa.String(4), nullable=True))
        b.add_column(sa.Column("episodes", sa.Integer, nullable=True))
        b.add_column(sa.Column("wiki_sitelinks", sa.Integer, nullable=True))
        b.create_index("ix_movies_kind", ["kind"])
        b.create_index("ix_movies_country", ["country"])
    with op.batch_alter_table("preferences") as b:
        b.add_column(sa.Column("favorite_people_json", sa.Text, nullable=False, server_default="[]"))
    op.create_table(
        "credits",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("movie_id", sa.Integer, sa.ForeignKey("movies.id", ondelete="CASCADE"), nullable=False),
        sa.Column("person_id", sa.String(16), nullable=False),
        sa.Column("name", sa.String(200), nullable=False),
        sa.Column("group", sa.String(16), nullable=False),
        sa.Column("role", sa.String(80), nullable=False),
        sa.Column("rank", sa.Integer, nullable=False, server_default="0"),
        sa.Column("sitelinks", sa.Integer, nullable=False, server_default="0"),
        sa.UniqueConstraint("movie_id", "group", "person_id", name="uq_credit_movie_group_person"),
    )
    op.create_index("ix_credits_movie_id", "credits", ["movie_id"])
    op.create_index("ix_credits_person_id", "credits", ["person_id"])
    op.create_index("ix_credits_name", "credits", ["name"])


def downgrade() -> None:
    op.drop_table("credits")
    with op.batch_alter_table("preferences") as b:
        b.drop_column("favorite_people_json")
    with op.batch_alter_table("movies") as b:
        b.drop_index("ix_movies_country")
        b.drop_index("ix_movies_kind")
        for c in ("wiki_sitelinks", "episodes", "country", "kind"):
            b.drop_column(c)
