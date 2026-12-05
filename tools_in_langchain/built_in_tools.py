
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.utilities import DuckDuckGoSearchAPIWrapper
import os


# Search Tool

wrapper = DuckDuckGoSearchAPIWrapper(
    backend="bing",
    region="us-en",
    time=None,
    max_results=5
)

search_tool = DuckDuckGoSearchRun(api_wrapper=wrapper)

results = search_tool.invoke("top news in india today")

print(results)

print(search_tool.name)
print(search_tool.description)
print(search_tool.args)


# Windows-compatible alternative to ShellTool

results = os.listdir(".")

print(results)


