
from langchain_core.tools import tool


# Step 1 - Create a function

def multiply(a, b):
    """Multiply two numbers"""
    return a * b


# Step 2 - Add type hints

def multiply(a: int, b: int) -> int:
    """Multiply two numbers"""
    return a * b


# Step 3 - Add tool decorator

@tool
def multiply(a: int, b: int) -> int:
    """Multiply two numbers"""
    return a * b


# Invoke the tool

result = multiply.invoke({"a": 3, "b": 5})

print(result)


# Tool properties

print(multiply.name)
print(multiply.description)
print(multiply.args)


# Complete JSON schema

print(multiply.args_schema.model_json_schema())
