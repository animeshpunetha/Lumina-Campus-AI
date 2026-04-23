from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    query: str = Field(min_length=3, max_length=2000)


class AskResponse(BaseModel):
    answer: str
    source: str
    score: float | None = None
    cached: bool = False
