import os
from typing import Literal

import rich
from dotenv import find_dotenv, load_dotenv
from langchain.agents.structured_output import ToolStrategy
from pydantic import BaseModel, Field
from tavily import TavilyClient

from deepagents import create_deep_agent


class WeatherReport(BaseModel):
    """A structured weather report with current conditions and forecast."""

    location: str = Field(description="The location for this weather report")
    temperature: float = Field(description="Current temperature in Fahrenheit")
    condition: str = Field(description="Current weather condition (e.g., sunny, cloudy, rainy)")
    humidity: int = Field(description="Humidity percentage")
    wind_speed: float = Field(description="Wind speed in km/h")
    forecast: str = Field(description="Brief forecast for the next 24 hours")


def main() -> None:
    load_dotenv(find_dotenv())

    tavily_api_key = os.getenv("TAVILY_API_KEY", default="")
    if not tavily_api_key:
        raise RuntimeError("TAVILY_API_KEY is required to run structured_output.py")

    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is required to run structured_output.py")

    tavily_client = TavilyClient(api_key=tavily_api_key)

    def internet_search(
        query: str,
        max_results: int = 5,
        topic: Literal["general", "news", "finance"] = "general",
        include_raw_content: bool = False,
    ):
        """Run a web search."""
        return tavily_client.search(
            query,
            max_results=max_results,
            include_raw_content=include_raw_content,
            topic=topic,
        )

    weather_instructions = """You are a weather research assistant.

Use the internet_search tool to find current weather information.
Return the final answer strictly in the requested structured format.

Interpret:
- temperature as Fahrenheit
- humidity as a whole-number percentage
- wind_speed as km/h
- forecast as a brief next-24-hours summary
"""

    agent = create_deep_agent(
        model="openai:gpt-5.4",
        response_format=ToolStrategy(schema=WeatherReport),
        tools=[internet_search],
        system_prompt=weather_instructions,
    )

    result = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "What's the weather like in Sunnyvale, CA?",
                }
            ]
        }
    )

    rich.print(result["structured_response"])


if __name__ == "__main__":
    main()
