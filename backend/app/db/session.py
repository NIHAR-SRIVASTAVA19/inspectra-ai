"""Engine and session dependency."""
from collections.abc import Iterator
from functools import lru_cache

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.config import get_settings


@lru_cache
def get_engine() -> Engine:
    return create_engine(get_settings().database_url, pool_pre_ping=True)


def get_session() -> Iterator[Session]:
    with sessionmaker(bind=get_engine(), expire_on_commit=False)() as session:
        yield session


def get_session_factory() -> sessionmaker[Session]:
    """Dependency for background tasks that need their own sessions."""
    return sessionmaker(bind=get_engine(), expire_on_commit=False)
