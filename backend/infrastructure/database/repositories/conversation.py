from datetime import datetime

from sqlalchemy import func, update

from backend.infrastructure.database.models.base import utc_now
from backend.infrastructure.database.models import Conversation
from backend.infrastructure.database.repositories.base import BaseRepository


class ConversationRepository(BaseRepository[Conversation]):
    model = Conversation
    writable_fields = frozenset({"title"})

    def create_conversation(self, title: str) -> Conversation:
        return self.create({"title": title})

    def get_conversation(self, conversation_id: str) -> Conversation | None:
        return self.get(conversation_id)

    def list_conversations(
        self, *, limit: int | None = None, offset: int = 0
    ) -> list[Conversation]:
        return self.list(
            order_by=(Conversation.updated_at.desc(), Conversation.conversation_id),
            limit=limit,
            offset=offset,
        )

    def rename_conversation(
        self, conversation_id: str, title: str
    ) -> Conversation | None:
        return self.update(conversation_id, {"title": title})

    def touch_conversation(
        self, conversation_id: str, *, interacted_at: datetime | None = None
    ) -> Conversation | None:
        statement = (
            update(Conversation)
            .where(Conversation.conversation_id == conversation_id)
            .values(
                updated_at=func.greatest(
                    Conversation.updated_at, interacted_at or utc_now()
                )
            )
            .returning(Conversation)
        )
        return self.session.scalars(
            statement, execution_options={"populate_existing": True}
        ).one_or_none()
