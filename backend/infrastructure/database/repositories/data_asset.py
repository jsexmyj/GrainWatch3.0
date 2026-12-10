from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from sqlalchemy import any_, or_, select
from sqlalchemy.orm import aliased

from backend.infrastructure.database.models import DataAsset, Execution
from backend.infrastructure.database.models.data_asset import AssetPayload
from backend.infrastructure.database.repositories.base import BaseRepository


@dataclass(frozen=True)
class AssetTrace:
    asset: DataAsset
    executions: list[Execution]
    input_assets: list[DataAsset]


class DataAssetRepository(BaseRepository[DataAsset]):
    model = DataAsset
    writable_fields = frozenset({"status"})
    reuse_on_conflict = True
    replay_mutable_fields = writable_fields

    def register_asset(
        self,
        data_id: str,
        name: str,
        data_type: str,
        source_type: str,
        *,
        producer_execution_id: str | None = None,
        storage_uri: str | None = None,
        inline_payload: AssetPayload | None = None,
        status: str = "available",
        asset_metadata: Mapping[str, Any] | None = None,
    ) -> DataAsset:
        return self.create(
            {
                "data_id": data_id,
                "name": name,
                "data_type": data_type,
                "source_type": source_type,
                "producer_execution_id": producer_execution_id,
                "storage_uri": storage_uri,
                "inline_payload": inline_payload,
                "status": status,
                "asset_metadata": dict(asset_metadata or {}),
            }
        )

    def get_asset(self, data_id: str) -> DataAsset | None:
        return self.get(data_id)

    def get_assets(self, data_ids: Sequence[str]) -> list[DataAsset]:
        """按引用顺序返回能解析的资源。"""
        if not data_ids:
            return []
        statement = select(DataAsset).where(DataAsset.data_id.in_(data_ids))
        assets = {asset.data_id: asset for asset in self.session.scalars(statement)}
        return [assets[data_id] for data_id in data_ids if data_id in assets]

    def list_produced_assets(self, execution_id: str) -> list[DataAsset]:
        return self.list(
            {"producer_execution_id": execution_id},
            (DataAsset.created_at, DataAsset.data_id),
        )

    def list_usable_assets(
        self,
        *,
        data_type: str | None = None,
        source_type: str | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[DataAsset]:
        filters = {"status": "available"}
        if data_type is not None:
            filters["data_type"] = data_type
        if source_type is not None:
            filters["source_type"] = source_type
        return self.list(
            filters,
            (DataAsset.created_at, DataAsset.data_id),
            limit=limit,
            offset=offset,
        )

    def update_asset_status(self, data_id: str, status: str) -> DataAsset | None:
        return self.update(data_id, {"status": status})

    def trace_asset(self, data_id: str) -> AssetTrace | None:
        asset = self.get(data_id)
        if asset is None:
            return None
        if asset.producer_execution_id is None:
            return AssetTrace(asset, [], [])

        ids = (
            select(Execution.execution_id)
            .where(Execution.execution_id == asset.producer_execution_id)
            .cte(recursive=True)
        )
        preceding = aliased(Execution)
        input_producers = (
            select(DataAsset.producer_execution_id)
            .where(DataAsset.data_id == any_(Execution.input_data_ids))
            .correlate(Execution)
        )
        ids = ids.union(
            select(preceding.execution_id)
            .select_from(ids)
            .join(Execution, Execution.execution_id == ids.c.execution_id)
            .join(
                preceding,
                or_(
                    preceding.execution_id == any_(Execution.depends_on_execution_ids),
                    preceding.execution_id.in_(input_producers),
                ),
            )
        )
        executions = list(
            self.session.scalars(
                select(Execution)
                .join(ids, Execution.execution_id == ids.c.execution_id)
                .order_by(Execution.started_at, Execution.execution_id)
            )
        )
        input_ids = dict.fromkeys(
            input_id
            for execution in executions
            for input_id in execution.input_data_ids
        )
        input_ids.pop(data_id, None)
        return AssetTrace(asset, executions, self.get_assets(list(input_ids)))
