import os
from collections.abc import Generator
from contextlib import contextmanager

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from backend.utils.paths import PATHS


load_dotenv(PATHS.root / ".env")
database_url = os.getenv("DATABASE_URL")
if not database_url:
    raise RuntimeError("缺少 DATABASE_URL，请在项目 .env 或环境变量中配置。")

engine = create_engine(database_url, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


@contextmanager
def get_session() -> Generator[Session, None, None]:
    """用 with 打开会话，正常退出时提交，异常退出时回滚。"""
    with SessionLocal.begin() as session:
        yield session
