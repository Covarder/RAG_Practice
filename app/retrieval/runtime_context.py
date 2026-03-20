from __future__ import annotations

from contextvars import ContextVar, Token


_REQUEST_FILTERS: ContextVar[dict] = ContextVar("request_filters", default={})
_REQUEST_ROUTE_HINT: ContextVar[str | None] = ContextVar("request_route_hint", default=None)


class RequestRuntimeContext:
    """请求级检索上下文管理器。"""

    def __init__(
        self,
        filters_var: ContextVar[dict] | None = None,
        route_var: ContextVar[str | None] | None = None,
    ) -> None:
        self._filters_var = filters_var or _REQUEST_FILTERS
        self._route_var = route_var or _REQUEST_ROUTE_HINT

    def set_request_context(self, filters: dict | None = None, route_hint: str | None = None) -> tuple[Token, Token]:
        token_filters = self._filters_var.set(filters or {})
        token_route = self._route_var.set(route_hint)
        return token_filters, token_route

    def reset_request_context(self, tokens: tuple[Token, Token]) -> None:
        token_filters, token_route = tokens
        self._filters_var.reset(token_filters)
        self._route_var.reset(token_route)

    def get_request_filters(self) -> dict:
        return self._filters_var.get() or {}

    def get_request_route_hint(self) -> str | None:
        return self._route_var.get()


RUNTIME_CONTEXT = RequestRuntimeContext()


def set_request_context(filters: dict | None = None, route_hint: str | None = None) -> tuple[Token, Token]:
    return RUNTIME_CONTEXT.set_request_context(filters=filters, route_hint=route_hint)


def reset_request_context(tokens: tuple[Token, Token]) -> None:
    RUNTIME_CONTEXT.reset_request_context(tokens)


def get_request_filters() -> dict:
    return RUNTIME_CONTEXT.get_request_filters()


def get_request_route_hint() -> str | None:
    return RUNTIME_CONTEXT.get_request_route_hint()


