
import os
import requests

from ddgs import DDGS

from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.prompts import PromptTemplate

from langchain_classic.agents import (
    create_react_agent,
    AgentExecutor
)


# Search tool

@tool
def duckduckgo_search(query: str) -> str:
    """Search the internet for factual information."""

    backends = [
        "bing",
        "duckduckgo",
        "brave",
        "yahoo",
        "wikipedia"
    ]

    for backend in backends:

        try:

            print(f"\nTrying backend: {backend}")

            results = DDGS(timeout=10).text(
                query,
                backend=backend,
                max_results=5
            )

            if results:

                print(f"Search successful: {backend}")

                return "\n\n".join(
                    f"Title: {result.get('title', '')}\n"
                    f"Content: {result.get('body', '')}\n"
                    f"URL: {result.get('href', '')}"
                    for result in results
                )

        except Exception as e:

            print(f"Search failed: {e}")

    return (
        "Search failed on all backends. "
        "Unable to verify the requested information."
    )


search_tool = duckduckgo_search


# Weather tool

@tool
def get_weather_data(city: str) -> dict:
    """
    This function fetches the current weather data
    for a given city.
    """

    api_key = os.getenv("WEATHERSTACK_API_KEY")

    if not api_key:
        return {"error": "Weatherstack API key is missing"}

    url = "https://api.weatherstack.com/current"

    params = {
        "access_key": api_key,
        "query": city
    }

    try:

        response = requests.get(
            url,
            params=params,
            timeout=15
        )

        response.raise_for_status()

        data = response.json()

        if data.get("success") is False:
            return {
                "error": data.get("error", {})
            }

        return data

    except (requests.RequestException, ValueError):

        return {
            "error": "Unable to fetch weather data"
        }


# Step 1: Initialize local LLM

llm = ChatOllama(
    model="llama3.2",
    temperature=0
)


# Step 2: ReAct prompt

prompt = PromptTemplate.from_template("""
Answer the following question using the available tools.

Tools:
{tools}

Use this format:

Question: the user's question
Thought: a brief description of the next step
Action: one of [{tool_names}]
Action Input: the input to the selected tool
Observation: the result returned by the tool

Repeat the action and observation steps as needed.

When you have enough information, respond with:

Final Answer: the answer to the original question

Do not invent weather information.
If a tool fails, report the failure honestly.

Question: {input}
Thought: {agent_scratchpad}
""")


# Step 3: Create the ReAct agent

agent = create_react_agent(
    llm=llm,
    tools=[search_tool, get_weather_data],
    prompt=prompt
)


# Step 4: Wrap it with AgentExecutor

agent_executor = AgentExecutor(
    agent=agent,
    tools=[search_tool, get_weather_data],
    verbose=True,
    handle_parsing_errors=True,
    max_iterations=10
)


# Step 5: Invoke

response = agent_executor.invoke({
    "input": "Find the capital of Madhya Pradesh, then find its current weather condition"
})


print("\nFinal Answer:")

print(response["output"])
