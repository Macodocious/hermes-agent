"""Unit tests for the Vercel AI Gateway (`ai-gateway`) provider profile.

The gateway is a plain OpenAI-compatible api-key provider, so this verifies the
profile is registered correctly and wires the expected identity, endpoint, auth
and catalog fields — the contract every downstream layer reads from.
"""

from __future__ import annotations

import pytest

TOKEN_PASS_MODELS = (
    "deepseek/deepseek-v4.1-flash",
    "moonshotai/kimi-k3",
    "moonshotai/kimi-k3.1-pro",
    "zai/glm-5.3",
    "zai/glm-5.3-flash",
    "zai/glm-5.4",
    "deepseek/deepseek-v4.1-flash-1017",
    "deepseek/deepseek-v4.1-flash-1214",
    "amazon/ergo-1.0",
)


@pytest.fixture
def ai_gateway_profile():
    """Resolve the registered ai-gateway profile via the provider registry.

    Importing ``model_tools`` triggers plugin discovery, which registers the
    profile. Going through ``get_provider_profile`` keeps the test honest about
    the actual registration path (name + alias resolution).
    """
    import model_tools  # noqa: F401
    import providers

    profile = providers.get_provider_profile("ai-gateway")
    assert profile is not None, "ai-gateway provider profile must be registered"
    return profile


class TestAIGatewayProfile:
    def test_identity_and_endpoint(self, ai_gateway_profile):
        assert ai_gateway_profile.name == "ai-gateway"
        assert ai_gateway_profile.api_mode == "chat_completions"
        assert ai_gateway_profile.auth_type == "api_key"
        assert ai_gateway_profile.base_url == "https://ai-gateway.vercel.sh/v1"
        assert ai_gateway_profile.get_hostname() == "ai-gateway.vercel.sh"

    @pytest.mark.parametrize(
        "alias", ["vercel", "vercel-ai-gateway", "ai_gateway", "aigateway"]
    )
    def test_alias_resolves(self, ai_gateway_profile, alias):
        import model_tools  # noqa: F401
        import providers

        assert providers.get_provider_profile(alias) is ai_gateway_profile

    def test_env_vars(self, ai_gateway_profile):
        # API key first, optional base-url override second (priority order).
        assert ai_gateway_profile.env_vars == (
            "AI_GATEWAY_API_KEY",
            "AI_GATEWAY_BASE_URL",
        )

    def test_default_model_is_deepseek_flash(self, ai_gateway_profile):
        # Entry [0] is the setup default (get_default_model_for_provider).
        assert ai_gateway_profile.fallback_models[0] == "deepseek/deepseek-v4.1-flash"

    def test_fallback_models_cover_token_pass(self, ai_gateway_profile):
        assert len(ai_gateway_profile.fallback_models) == 9
        assert set(ai_gateway_profile.fallback_models) == set(TOKEN_PASS_MODELS)

    def test_attribution_headers(self, ai_gateway_profile):
        assert ai_gateway_profile.default_headers.get("X-Title") == "Hermes Agent"
        assert "HTTP-Referer" in ai_gateway_profile.default_headers

    def test_aux_model(self, ai_gateway_profile):
        assert ai_gateway_profile.default_aux_model == "google/gemini-3-flash"

    def test_auth_registry_extends_from_profile(self, ai_gateway_profile):
        # The auth registry reads the profile's env_vars at startup: the key
        # var becomes the credential and the _BASE_URL var the override.
        import model_tools  # noqa: F401
        from hermes_cli.auth import PROVIDER_REGISTRY

        entry = PROVIDER_REGISTRY["ai-gateway"]
        assert entry.inference_base_url == "https://ai-gateway.vercel.sh/v1"
        assert entry.base_url_env_var == "AI_GATEWAY_BASE_URL"
        assert entry.api_key_env_vars == ("AI_GATEWAY_API_KEY",)


class TestAIGatewayReasoning:
    """``build_api_kwargs_extras`` forwards the reasoning config as extra_body."""

    def test_reasoning_config_passes_through(self, ai_gateway_profile):
        extra_body, top_level = ai_gateway_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": True, "effort": "high"},
            supports_reasoning=True,
        )
        assert extra_body == {"reasoning": {"enabled": True, "effort": "high"}}
        assert top_level == {}

    def test_no_config_defaults_reasoning_on(self, ai_gateway_profile):
        extra_body, top_level = ai_gateway_profile.build_api_kwargs_extras(
            supports_reasoning=True
        )
        assert extra_body == {"reasoning": {"enabled": True, "effort": "medium"}}
        assert top_level == {}

    def test_unsupported_model_sends_nothing(self, ai_gateway_profile):
        extra_body, top_level = ai_gateway_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": True, "effort": "high"},
            supports_reasoning=False,
        )
        assert extra_body == {}
        assert top_level == {}
