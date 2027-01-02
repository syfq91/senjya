"""Integration tests for per-library online metadata provider ranking."""

import uuid

import httpx
import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

import app.api.v1.metadata as metadata_module
from app.db.models import Library, Setting
from app.services.metadata.local import LocalProvider
from app.services.metadata.matching import MetadataMatcher
from app.services.metadata.registry import MetadataRegistry, get_library_setting_key
from tests.support import FakeBookProvider, FakeProvider

ADMIN = {"username": "admin", "password": "correct horse"}


async def _setup(client: httpx.AsyncClient) -> dict[str, str]:
    response = await client.post("/api/v1/auth/setup", json=ADMIN)
    assert response.status_code == 201, response.text
    return response.json()


def _bearer(tokens: dict[str, str]) -> dict[str, str]:
    return {"Authorization": f"Bearer {tokens['access_token']}"}


class _NamedBookProvider(FakeBookProvider):
    def __init__(self, name: str, *, is_enabled: bool = True) -> None:
        super().__init__()
        self.name = name
        self._is_enabled = is_enabled

    @property
    def enabled(self) -> bool:
        return self._is_enabled


async def _seed_library(
    sessionmaker: async_sessionmaker[AsyncSession],
    lib_type: str = "book",
) -> str:
    async with sessionmaker() as session:
        library = Library(name=f"Lib {uuid.uuid4().hex[:8]}", type=lib_type)
        session.add(library)
        await session.commit()
        return library.id


def _install_book_providers(monkeypatch: pytest.MonkeyPatch) -> None:
    def build(settings, app_sessionmaker, plugin_manager):  # type: ignore[no-untyped-def]
        registry = MetadataRegistry(sessionmaker=app_sessionmaker)
        registry.register(LocalProvider())
        registry.register(FakeProvider(), supported_types=("movie", "series", "tv"))
        registry.register(_NamedBookProvider("openlibrary"), supported_types=("book",))
        registry.register(_NamedBookProvider("googlebooks"), supported_types=("book",))
        registry.register(
            _NamedBookProvider("disabled_books", is_enabled=False), supported_types=("book",)
        )
        return MetadataMatcher(settings, app_sessionmaker, registry=registry)

    monkeypatch.setattr(metadata_module, "build_matcher", build)


async def test_get_and_update_library_metadata_providers(
    api_client: httpx.AsyncClient,
    db_sessionmaker: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    admin = await _setup(api_client)
    _install_book_providers(monkeypatch)
    library_id = await _seed_library(db_sessionmaker, "book")

    # Initial GET returns eligible enabled online providers in default order.
    res = await api_client.get(
        f"/api/v1/admin/libraries/{library_id}/metadata-providers",
        headers=_bearer(admin),
    )
    assert res.status_code == 200, res.text
    assert res.json() == {
        "library_id": library_id,
        "providers": ["openlibrary", "googlebooks"],
        "custom_order": None,
    }

    # Reorder providers.
    res = await api_client.put(
        f"/api/v1/admin/libraries/{library_id}/metadata-providers",
        headers=_bearer(admin),
        json={"providers": ["googlebooks", "openlibrary"]},
    )
    assert res.status_code == 200, res.text
    assert res.json() == {
        "library_id": library_id,
        "providers": ["googlebooks", "openlibrary"],
        "custom_order": ["googlebooks", "openlibrary"],
    }

    # Persisted in settings table and returned on subsequent GET.
    async with db_sessionmaker() as session:
        row = await session.get(Setting, get_library_setting_key(library_id))
        assert row is not None
        assert row.value == '["googlebooks", "openlibrary"]'

    res = await api_client.get(
        f"/api/v1/admin/libraries/{library_id}/metadata-providers",
        headers=_bearer(admin),
    )
    assert res.status_code == 200
    assert res.json()["providers"] == ["googlebooks", "openlibrary"]

    # Partial list puts unlisted eligible providers at the end.
    res = await api_client.put(
        f"/api/v1/admin/libraries/{library_id}/metadata-providers",
        headers=_bearer(admin),
        json={"providers": ["googlebooks"]},
    )
    assert res.status_code == 200
    assert res.json() == {
        "library_id": library_id,
        "providers": ["googlebooks", "openlibrary"],
        "custom_order": ["googlebooks"],
    }

    # Empty list resets to default order and deletes setting row.
    res = await api_client.put(
        f"/api/v1/admin/libraries/{library_id}/metadata-providers",
        headers=_bearer(admin),
        json={"providers": []},
    )
    assert res.status_code == 200
    assert res.json() == {
        "library_id": library_id,
        "providers": ["openlibrary", "googlebooks"],
        "custom_order": None,
    }
    async with db_sessionmaker() as session:
        assert await session.get(Setting, get_library_setting_key(library_id)) is None


async def test_update_library_metadata_providers_validation_and_not_found(
    api_client: httpx.AsyncClient,
    db_sessionmaker: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    admin = await _setup(api_client)
    _install_book_providers(monkeypatch)
    library_id = await _seed_library(db_sessionmaker, "book")

    # Unknown provider
    res = await api_client.put(
        f"/api/v1/admin/libraries/{library_id}/metadata-providers",
        headers=_bearer(admin),
        json={"providers": ["nonexistent"]},
    )
    assert res.status_code == 422
    assert res.json()["error"]["code"] == "invalid_metadata_provider"

    # Local provider is not rankable
    res = await api_client.put(
        f"/api/v1/admin/libraries/{library_id}/metadata-providers",
        headers=_bearer(admin),
        json={"providers": ["local"]},
    )
    assert res.status_code == 422
    assert res.json()["error"]["code"] == "invalid_metadata_provider"

    # Wrong library type provider
    res = await api_client.put(
        f"/api/v1/admin/libraries/{library_id}/metadata-providers",
        headers=_bearer(admin),
        json={"providers": ["fake"]},
    )
    assert res.status_code == 422
    assert res.json()["error"]["code"] == "invalid_metadata_provider"

    # Duplicate provider
    res = await api_client.put(
        f"/api/v1/admin/libraries/{library_id}/metadata-providers",
        headers=_bearer(admin),
        json={"providers": ["openlibrary", "openlibrary"]},
    )
    assert res.status_code == 422
    assert res.json()["error"]["code"] == "duplicate_metadata_provider"

    # Missing library returns 404
    res = await api_client.get(
        "/api/v1/admin/libraries/does-not-exist/metadata-providers",
        headers=_bearer(admin),
    )
    assert res.status_code == 404
    assert res.json()["error"]["code"] == "library_not_found"

    res = await api_client.put(
        "/api/v1/admin/libraries/does-not-exist/metadata-providers",
        headers=_bearer(admin),
        json={"providers": ["openlibrary"]},
    )
    assert res.status_code == 404
    assert res.json()["error"]["code"] == "library_not_found"


async def test_delete_library_cleans_up_provider_order_setting(
    api_client: httpx.AsyncClient,
    db_sessionmaker: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    admin = await _setup(api_client)
    _install_book_providers(monkeypatch)
    library_id = await _seed_library(db_sessionmaker, "book")

    res = await api_client.put(
        f"/api/v1/admin/libraries/{library_id}/metadata-providers",
        headers=_bearer(admin),
        json={"providers": ["googlebooks", "openlibrary"]},
    )
    assert res.status_code == 200

    res = await api_client.delete(
        f"/api/v1/libraries/{library_id}",
        headers=_bearer(admin),
    )
    assert res.status_code == 204

    async with db_sessionmaker() as session:
        assert await session.get(Setting, get_library_setting_key(library_id)) is None
