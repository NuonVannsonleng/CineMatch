"""initial schema: users, movies, ratings, watchlist, preferences, sync_state

Revision ID: 0001_initial
Revises:
Create Date: 2026-12-11
"""
import sqlalchemy as sa
from alembic import op

revision = "0001_initial"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("email", sa.String(255), nullable=False),
        sa.Column("password_hash", sa.String(255), nullable=False),
        sa.Column("display_name", sa.String(80), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_users_email", "users", ["email"], unique=True)

    op.create_table(
        "movies",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("movielens_id", sa.Integer, nullable=True),
        sa.Column("tmdb_id", sa.Integer, nullable=True),
        sa.Column("imdb_id", sa.String(16), nullable=True),
        sa.Column("title", sa.String(300), nullable=False),
        sa.Column("alt_title", sa.String(300), nullable=True),
        sa.Column("genres", sa.String(300), nullable=False, server_default=""),
        sa.Column("overview", sa.Text, nullable=True),
        sa.Column("year", sa.Integer, nullable=True),
        sa.Column("release_date", sa.String(10), nullable=True),
        sa.Column("runtime", sa.Integer, nullable=True),
        sa.Column("poster_path", sa.String(200), nullable=True),
        sa.Column("backdrop_path", sa.String(200), nullable=True),
        sa.Column("original_language", sa.String(8), nullable=True),
        sa.Column("tagline", sa.String(400), nullable=True),
        sa.Column("director", sa.String(200), nullable=True),
        sa.Column("cast_json", sa.Text, nullable=True),
        sa.Column("keywords_json", sa.Text, nullable=True),
        sa.Column("trailer_key", sa.String(40), nullable=True),
        sa.Column("tmdb_vote_average", sa.Float, nullable=True),
        sa.Column("tmdb_vote_count", sa.Integer, nullable=True),
        sa.Column("tmdb_popularity", sa.Float, nullable=True),
        sa.Column("collections", sa.String(200), nullable=False, server_default=""),
        sa.Column("ml_rating_count", sa.Integer, nullable=False, server_default="0"),
        sa.Column("ml_rating_mean", sa.Float, nullable=True),
        sa.Column("ml_bayes_rating", sa.Float, nullable=True),
        sa.Column("source", sa.String(20), nullable=False, server_default="movielens"),
        sa.Column("details_synced_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_movies_movielens_id", "movies", ["movielens_id"], unique=True)
    op.create_index("ix_movies_tmdb_id", "movies", ["tmdb_id"], unique=True)
    op.create_index("ix_movies_title", "movies", ["title"])
    op.create_index("ix_movies_year", "movies", ["year"])

    op.create_table(
        "ratings",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("user_id", sa.Integer, sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("movie_id", sa.Integer, sa.ForeignKey("movies.id", ondelete="CASCADE"), nullable=False),
        sa.Column("rating", sa.Float, nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("user_id", "movie_id", name="uq_rating_user_movie"),
        sa.CheckConstraint("rating >= 0.5 AND rating <= 5.0", name="ck_rating_range"),
    )
    op.create_index("ix_ratings_user_id", "ratings", ["user_id"])
    op.create_index("ix_ratings_movie_id", "ratings", ["movie_id"])

    op.create_table(
        "watchlist",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("user_id", sa.Integer, sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("movie_id", sa.Integer, sa.ForeignKey("movies.id", ondelete="CASCADE"), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("user_id", "movie_id", name="uq_watchlist_user_movie"),
    )
    op.create_index("ix_watchlist_user_id", "watchlist", ["user_id"])
    op.create_index("ix_watchlist_movie_id", "watchlist", ["movie_id"])

    op.create_table(
        "preferences",
        sa.Column("user_id", sa.Integer, sa.ForeignKey("users.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("favorite_genres", sa.String(300), nullable=False, server_default=""),
        sa.Column("onboarding_completed", sa.Boolean, nullable=False, server_default=sa.false()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "sync_state",
        sa.Column("key", sa.String(80), primary_key=True),
        sa.Column("value", sa.Text, nullable=False, server_default=""),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade() -> None:
    for t in ("sync_state", "preferences", "watchlist", "ratings", "movies", "users"):
        op.drop_table(t)
