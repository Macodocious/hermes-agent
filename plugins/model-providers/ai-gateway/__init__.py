"""Vercel AI Gateway provider profile: attribution headers + reasoning passthrough."""

from typing import Any

from providers import register_provider
from providers.base import ProviderProfile


class VercelAIGatewayProfile(ProviderProfile):
    """Vercel AI Gateway — attribution headers + reasoning passthrough."""

    def build_api_kwargs_extras(
        self,
        *,
        reasoning_config: dict | None = None,
        supports_reasoning: bool = True,
        **ctx: Any,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if not supports_reasoning:
            return {}, {}
        reasoning = (
            dict(reasoning_config)
            if reasoning_config is not None
            else {"enabled": True, "effort": "medium"}
        )
        return {"reasoning": reasoning}, {}


vercel = VercelAIGatewayProfile(
    name="ai-gateway",
    aliases=("vercel", "vercel-ai-gateway", "ai_gateway", "aigateway"),
    env_vars=("AI_GATEWAY_API_KEY", "AI_GATEWAY_BASE_URL"),
    base_url="https://ai-gateway.vercel.sh/v1",
    default_headers={
        "HTTP-Referer": "https://hermes-agent.nousresearch.com",
        "X-Title": "Hermes Agent",
    },
    default_aux_model="google/gemini-3-flash",
    fallback_models=(
        "deepseek/deepseek-v4.1-flash",
        "moonshotai/kimi-k3",
        "moonshotai/kimi-k3.1-pro",
        "zai/glm-5.3",
        "zai/glm-5.3-flash",
        "zai/glm-5.4",
        "deepseek/deepseek-v4.1-flash-1017",
        "deepseek/deepseek-v4.1-flash-1214",
        "amazon/ergo-1.0",
    ),
)

register_provider(vercel)
