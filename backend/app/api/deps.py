from sqlalchemy import text
from sqlalchemy.orm import Session

from backend.app.config import Settings, get_settings
from backend.app.db.session import get_db


def database_status(db: Session) -> str:
    try:
        db.execute(text("SELECT 1"))
    except Exception:
        return "unavailable"
    return "ok"


__all__ = ["Settings", "database_status", "get_db", "get_settings"]
