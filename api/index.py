"""Vercel serverless entrypoint exposing the FastAPI application."""

from app.main import app


class _VercelPathMiddleware:
    """Normalize Vercel entrypoint prefixes before FastAPI routing."""

    def __init__(self, asgi_app) -> None:
        self._asgi_app = asgi_app

    async def __call__(self, scope, receive, send) -> None:
        if scope.get("type") == "http":
            path = scope.get("path", "/")
            for prefix in ("/api/index.py", "/api/index"):
                if path == prefix:
                    scope = {**scope, "path": "/"}
                    break
                if path.startswith(f"{prefix}/"):
                    scope = {**scope, "path": path[len(prefix) :]}
                    break
        await self._asgi_app(scope, receive, send)


app.add_middleware(_VercelPathMiddleware)

__all__ = ["app"]
