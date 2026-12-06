
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
import requests


# Initialize local LLM

llm = ChatOllama(
    model="llama3.2",
    temperature=0
)


# Tool creation

@tool
def multiply(a: int, b: int) -> int:
    """Given 2 numbers a and b this tool returns their product"""
    return a * b


print(multiply.invoke({"a": 3, "b": 4}))

print(multiply.name)
print(multiply.description)
print(multiply.args)
