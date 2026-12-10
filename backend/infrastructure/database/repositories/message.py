from collections.abc import Mapping, Sequence
from typing import Any

from backend.infrastructure.database.models import Message, Task
from backend.infrastructure.database.repositories.base import BaseRepository
from backend.infrastructure.database.repositories.conversation import (
    ConversationRepository,
)


class MessageRepository(BaseRepository[Message]):
    model = Message
    writable_fields = frozenset({"task_id"})

    def create(self, data: Mapping[str, Any]) -> Message:
        message = super().create(data)
        ConversationRepository(self.session).touch_conversation(
            message.conversation_id, interacted_at=message.created_at
        )
        return message

    def append_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        *,
        task_id: str | None = None,
        data_ids: Sequence[str] = (),
        evidence_ids: Sequence[str] = (),
    ) -> Message:
        return self.create(
            {
                "conversation_id": conversation_id,
                "role": role,
                "content": content,
                "task_id": task_id,
                "data_ids": list(data_ids),
                "evidence_ids": list(evidence_ids),
            }
        )

    def bind_message_task(self, message_id: str, task_id: str) -> Message | None:
        return self.update(message_id, {"task_id": task_id})

    def list_messages(self, conversation_id: str) -> list[Message]:
        return self.list(
            {"conversation_id": conversation_id},
            (Message.created_at, Message.message_id),
        )

    def list_task_messages(self, task_id: str) -> list[Message]:
        return self.list({"task_id": task_id}, (Message.created_at, Message.message_id))

    def get_message(self, message_id: str) -> Message | None:
        return self.get(message_id)

    def _validate_create(self, data: Mapping[str, Any]) -> None:
        super()._validate_create(data)
        self._validate_task(data["conversation_id"], data.get("task_id"))

    def _validate_update(self, record: Message, changes: Mapping[str, Any]) -> None:
        self._validate_task(record.conversation_id, changes.get("task_id"))

    def _validate_task(self, conversation_id: str, task_id: str | None) -> None:
        if task_id is None:
            return
        task = self.session.get(Task, task_id)
        if task is None:
            raise LookupError(f"任务不存在：{task_id}")
        if task.conversation_id != conversation_id:
            raise ValueError("消息与关联任务必须属于同一会话。")
