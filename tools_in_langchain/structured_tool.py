
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field


# Step 1 - Define input schema

class MultiplyInput(BaseModel):

    a: int = Field(
        ...,
        description="The first number to multiply"
    )

    b: int = Field(
        ...,
        description="The second number to multiply"
    )


# Step 2 - Create a normal Python function

def multiply_func(a: int, b: int) -> int:
    return a * b


# Step 3 - Create StructuredTool

multiply_tool = StructuredTool.from_function(
    func=multiply_func,
    name="multiply",
    description="Multiply two numbers",
    args_schema=MultiplyInput
)


# Step 4 - Invoke the tool

result = multiply_tool.invoke({"a": 3, "b": 3})

print(result)

print(multiply_tool.name)
print(multiply_tool.description)
print(multiply_tool.args)
