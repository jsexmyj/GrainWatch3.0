from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy import MetaData
from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    """业务表共用的 ORM 基类。"""

    metadata = MetaData(
        naming_convention={
            "ix": "ix_%(column_0_label)s",
            "uq": "uq_%(table_name)s_%(column_0_name)s",
            "ck": "ck_%(table_name)s_%(constraint_name)s",
            "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
            "pk": "pk_%(table_name)s",
        }
    )
    pass

def new_id() -> str:
    """新记录使用 UUID 字符串，兼容现有契约中的非 UUID 字符串 ID。"""
    return str(uuid4())


def utc_now() -> datetime:
    return datetime.now(timezone.utc)
