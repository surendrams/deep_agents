def main():
    print("Hello from deep-agents!")

    import os
    from typing import Literal
    from tavily import TavilyClient
    from deepagents import create_deep_agent
    from deepagents.middleware.subagents import SubAgent, CompiledSubAgent
    import rich

    tavily_client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])

    def internet_search(
        query: str,
        max_results: int = 5,
        topic: Literal["general", "news", "finance"] = "general",
        include_raw_content: bool = False,
    ):
        """Run a web search"""
        return tavily_client.search(
            query,
            max_results=max_results,
            include_raw_content=include_raw_content,
            topic=topic,
        )

    # System prompt to steer the agent to be an expert researcher
    research_instructions = """You are an expert researcher. Your job is to conduct thorough research and then write a polished report.

You have access to an internet search tool as your primary means of gathering information.

## `internet_search`

Use this to run an internet search for a given query. You can specify the max number of results to return, the topic, and whether raw content should be included.
"""
     
    # Create the main agent with the specified model, tools, and system prompt. The agent will use the `internet_search` tool to gather information as needed. */
    # 
    # agent = create_deep_agent(
    #    model="gpt-5.4",
    #     tools=[internet_search],
    #     system_prompt=research_instructions,
    # )
    #
    

    research_subagent: SubAgent = {
        "name": "research-agent",
        "description": "Used to research more in depth questions",
        "system_prompt": "You are a great researcher",
        "tools": [internet_search],
        "model": "gpt-5.4",  # Optional override, defaults to main agent model
    }
    subagents: list[SubAgent | CompiledSubAgent] = [research_subagent]

    agent = create_deep_agent (
        model="gpt-5.4",
        system_prompt=research_instructions,
        subagents=subagents
    )

    result = agent.invoke({"messages": [{"role": "user", "content": "What is langgraph?"}]})

    # Print the agent's response
    rich.print(result["messages"][-1].content)
    


if __name__ == "__main__":
    import os
    from dotenv import load_dotenv, find_dotenv
    load_dotenv(find_dotenv())

    os.environ["TAVILY_API_KEY"] = os.getenv("TAVILY_API_KEY", default="")

    main()
