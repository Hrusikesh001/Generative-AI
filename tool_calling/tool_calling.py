
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage


# Step 1 - Tool creation

@tool
def multiply(a: int, b: int) -> int:
    """Given 2 numbers a and b this tool returns their product"""
    return a * b


# Step 2 - Initialize local LLM

llm = ChatOllama(
    model="llama3.2",
    temperature=0
)


# Step 3 - Tool binding

llm_with_tools = llm.bind_tools([multiply])


# Step 4 - Create user message

query = HumanMessage("can you multiply 3 with 1000")

messages = [query]

print("\nInitial Messages:")
print(messages)


# Step 5 - Invoke the LLM

result = llm_with_tools.invoke(messages)

messages.append(result)

print("\nMessages After LLM Invocation:")
print(messages)

print("\nTool Calls:")
print(result.tool_calls)


# Step 6 - Execute the tool

tool_result = multiply.invoke(result.tool_calls[0])

print("\nTool Result:")
print(tool_result)


# Step 7 - Append tool result

messages.append(tool_result)

print("\nMessages After Tool Execution:")
print(messages)


# Step 8 - Generate final answer

final_result = llm_with_tools.invoke(messages)

print("\nFinal Answer:")
print(final_result.content)


