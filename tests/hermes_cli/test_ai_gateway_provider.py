"""Focused tests for Vercel AI Gateway (`ai-gateway`) first-class provider wiring.

Covers the catalog overlay, the alias rows, the env-var records and runtime
resolution of the `vercel` alias, so a later refactor that drops any of them
fails here instead of at the user's first request.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

if "dotenv" not in sys.modules:
    fake_dotenv = types.ModuleType("dotenv")
    fake_dotenv.load_dotenv = lambda *args, **kwargs: None
    sys.modules["dotenv"] = fake_dotenv

ALIASES = ("vercel", "vercel-ai-gateway", "ai_gateway", "aigateway")
BASE_URL = "https://ai-gateway.vercel.sh/v1"


class TestAIGatewayResolver:
    def test_resolve_provider_full_recognizes_ai_gateway(self):
        from hermes_cli.providers import resolve_provider_full

        pdef = resolve_provider_full("ai-gateway", {}, [])
        assert pdef is not None, (
            "resolve_provider_full('ai-gateway') returned None — config "
            "`provider: ai-gateway` would be discarded and auto-detect would win"
        )
        assert pdef.id == "ai-gateway"
        assert pdef.base_url == BASE_URL
        assert "AI_GATEWAY_API_KEY" in pdef.api_key_env_vars

    def test_get_provider_returns_ai_gateway_def(self):
        from hermes_cli.providers import get_provider

        pdef = get_provider("ai-gateway")
        assert pdef is not None and pdef.id == "ai-gateway"
        assert pdef.transport == "openai_chat"

    @pytest.mark.parametrize("alias", ALIASES)
    def test_alias_normalizes_to_ai_gateway(self, alias):
        from hermes_cli.providers import normalize_provider, resolve_provider_full

        assert normalize_provider(alias) == "ai-gateway"
        pdef = resolve_provider_full(alias, {}, [])
        assert pdef is not None and pdef.id == "ai-gateway"

    @pytest.mark.parametrize("alias", ALIASES)
    def test_auth_resolve_provider_maps_alias(self, alias):
        import model_tools  # noqa: F401
        from hermes_cli.auth import resolve_provider

        assert resolve_provider(alias) == "ai-gateway"

    def test_runtime_resolves_vercel_alias_to_gateway(self, monkeypatch):
        import model_tools  # noqa: F401
        from hermes_cli.runtime_provider import resolve_runtime_provider

        monkeypatch.setenv("AI_GATEWAY_API_KEY", "test-gateway-key")
        monkeypatch.delenv("AI_GATEWAY_BASE_URL", raising=False)

        resolved = resolve_runtime_provider(requested="vercel")
        assert resolved["provider"] == "ai-gateway"
        assert resolved["base_url"] == BASE_URL
        assert resolved["api_mode"] == "chat_completions"


class TestAIGatewayOverlay:
    def test_overlay_exists(self):
        from hermes_cli.providers import HERMES_OVERLAYS

        assert "ai-gateway" in HERMES_OVERLAYS
        overlay = HERMES_OVERLAYS["ai-gateway"]
        assert overlay.transport == "openai_chat"
        assert overlay.extra_env_vars == ("AI_GATEWAY_API_KEY",)
        assert overlay.base_url_override == BASE_URL
        assert overlay.base_url_env_var == "AI_GATEWAY_BASE_URL"

    def test_provider_label(self):
        from hermes_cli.providers import get_label

        assert get_label("ai-gateway") == "Vercel AI Gateway"


class TestAIGatewayEnvCatalog:
    def test_optional_env_vars_include_ai_gateway(self):
        from hermes_cli.config import OPTIONAL_ENV_VARS

        assert "AI_GATEWAY_API_KEY" in OPTIONAL_ENV_VARS
        assert OPTIONAL_ENV_VARS["AI_GATEWAY_API_KEY"]["category"] == "provider"
        assert OPTIONAL_ENV_VARS["AI_GATEWAY_API_KEY"]["password"] is True
        assert OPTIONAL_ENV_VARS["AI_GATEWAY_API_KEY"]["url"]

        assert "AI_GATEWAY_BASE_URL" in OPTIONAL_ENV_VARS
        assert OPTIONAL_ENV_VARS["AI_GATEWAY_BASE_URL"]["category"] == "provider"
        assert OPTIONAL_ENV_VARS["AI_GATEWAY_BASE_URL"]["password"] is False
        assert OPTIONAL_ENV_VARS["AI_GATEWAY_BASE_URL"]["advanced"] is True

    def test_dashboard_group_prefix(self):
        page = (
            Path(__file__).resolve().parents[2] / "web" / "src" / "pages" / "EnvPage.tsx"
        )
        assert 'prefix: "AI_GATEWAY_"' in page.read_text(encoding="utf-8")
