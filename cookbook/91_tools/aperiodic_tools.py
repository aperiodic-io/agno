"""
Aperiodic Tools
===============

Demonstrates market microstructure research on perpetual futures with Aperiodic:
symbol search, OHLCV bars, derivatives (funding, open interest, basis) and order
flow and liquidity metrics, for Binance, OKX and Hyperliquid.

Requirements:
- `uv pip install -U agno openai "aperiodic[pandas]"` (the aperiodic SDK needs Python 3.11+)

An API key is optional. Without one, the tools use Aperiodic's public preview, which
serves a small fixed sample (for example the Binance BTC-USDT perpetual at 5m for May 2025).
A key covers more markets and dates; make one at https://aperiodic.io/home/api and set:

    export APERIODIC_API_KEY="your_api_key"
"""

from agno.agent import Agent
from agno.tools.aperiodic import AperiodicTools

# ---------------------------------------------------------------------------
# Create Agent
# ---------------------------------------------------------------------------

agent = Agent(
    name="Market Microstructure Agent",
    tools=[AperiodicTools()],
    instructions=[
        "Use aperiodic_symbol_search when you are unsure of a symbol id or the dates it covers.",
        "Pick a coarse interval for long date ranges.",
        "Quote the numbers the tools return and name the exchange, symbol and UTC dates they cover.",
        "If a tool reports a plan or preview limit, say so instead of guessing.",
    ],
    markdown=True,
)

# ---------------------------------------------------------------------------
# Run Agent
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    agent.print_response(
        "How did BTC-USDT perpetual price move on Binance on 1 May 2025, using 1h bars?",
        stream=True,
    )
    agent.print_response(
        "Using 5m bars, summarize taker flow on the Binance BTC-USDT perpetual on 1 May 2025.",
        stream=True,
    )
