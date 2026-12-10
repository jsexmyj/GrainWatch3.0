from collections.abc import Collection, Mapping, Sequence
from typing import Any, Generic, TypeVar

from sqlalchemy import SQLColumnExpression, inspect, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from backend.infrastructure.database.models.base import Base

ModelT = TypeVar("ModelT", bound=Base)


class BaseRepository(Generic[ModelT]):
    """统一字段检查、ORM 操作与 flush，事务由调用方管理。"""

    model: type[ModelT]
    writable_fields: frozenset[str] = frozenset()
    allow_delete = False
    reuse_on_conflict = False
    replay_mutable_fields: frozenset[str] = frozenset()

    def __init__(self, session: Session) -> None:
        self.session = session

    def create(self, data: Mapping[str, Any]) -> ModelT:
        self._validate_create(data)
        if self.reuse_on_conflict:
            return self._create_once(data)
        record = self.model(**data)
        self.session.add(record)
        self.session.flush()
        return record

    def get(self, record_id: str) -> ModelT | None:
        return self.session.get(self.model, record_id)

    def list(
        self,
        filters: Mapping[str, Any] | None = None,
        order_by: Sequence[SQLColumnExpression[Any]] = (),
        *,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[ModelT]:
        mapper = inspect(self.model)
        statement = select(self.model)
        if filters:
            self._check_fields(filters, mapper.columns.keys())
            statement = statement.filter_by(**filters)
        statement = statement.order_by(*(order_by or mapper.primary_key))
        return list(self.session.scalars(statement.limit(limit).offset(offset)))

    def update(self, record_id: str, changes: Mapping[str, Any]) -> ModelT | None:
        if not self.writable_fields:
            raise ValueError(f"{self.model.__name__} 不支持通用更新。")
        self._check_fields(changes, self.writable_fields)
        record = self._get_for_update(record_id)
        if record is None:
            return None
        self._validate_update(record, changes)
        return self._apply_changes(record, changes)

    def delete(self, record_id: str) -> bool:
        if not self.allow_delete:
            raise ValueError(f"{self.model.__name__} 不开放删除操作。")
        record = self.get(record_id)
        if record is None:
            return False
        self.session.delete(record)
        self.session.flush()
        return True

    @staticmethod
    def _check_fields(data: Mapping[str, Any], fields: Collection[str]) -> None:
        unknown = set(data).difference(fields)
        if unknown:
            raise ValueError(f"未知或不可写字段：{', '.join(sorted(unknown))}")

    def _validate_create(self, data: Mapping[str, Any]) -> None:
        columns = inspect(self.model).columns
        self._check_fields(data, columns.keys())
        required = {
            column.key
            for column in columns
            if not column.nullable
            and column.default is None
            and column.server_default is None
        }
        null_fields = {
            key
            for key, value in data.items()
            if value is None and not columns[key].nullable
        }
        missing = required.difference(data) | null_fields
        if missing:
            raise ValueError(f"缺少非空字段：{', '.join(sorted(missing))}")

    def _validate_update(self, record: ModelT, changes: Mapping[str, Any]) -> None:
        """子类可在更新前检查记录相关的约束。"""

    def _get_for_update(self, record_id: str) -> ModelT | None:
        # PostgreSQL FOR NO KEY UPDATE 允许并行插入引用此行的记录。
        return self.session.get(
            self.model,
            record_id,
            populate_existing=True,
            with_for_update={"key_share": True},
        )

    def _apply_changes(self, record: ModelT, changes: Mapping[str, Any]) -> ModelT:
        for field, value in changes.items():
            setattr(record, field, value)
        self.session.flush()
        return record

    def _create_once(self, data: Mapping[str, Any]) -> ModelT:
        """复用同一操作的记录，保留已经写入的状态和历史。"""
        (primary_key,) = inspect(self.model).primary_key
        key = primary_key.key
        assert key is not None
        statement = (
            insert(self.model)
            .values(**data)
            .on_conflict_do_nothing(index_elements=[primary_key])
            .returning(self.model)
        )
        record = self.session.scalars(statement).one_or_none()
        if record is not None:
            return record

        same_content = [
            getattr(self.model, field).is_not_distinct_from(value)
            for field, value in data.items()
            if field != key and field not in self.replay_mutable_fields
        ]
        record = self.session.scalars(
            select(self.model).where(primary_key == data[key], *same_content),
            execution_options={"populate_existing": True},
        ).one_or_none()
        if record is None:
            raise ValueError(f"{self.model.__name__} ID 已对应其他内容。")
        return record
