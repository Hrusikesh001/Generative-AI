
from langchain_community.retrievers import WikipediaRetriever
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Wikipedia Retriever
retriever = WikipediaRetriever(
    top_k_results=1,
    lang="en"
)

query = "History of India and Pakistan relations"

docs = retriever.invoke(query)

# Display retrieved documents
for doc in docs:
    print("Title:", doc.metadata.get("title"))
    print("Source:", doc.metadata.get("source"))

# Create context
context = "\n\n".join(
    doc.page_content for doc in docs
)

# Local LLM
model = ChatOllama(
    model="llama3.2",
    temperature=0
)

prompt = PromptTemplate.from_template("""
You are a factual research assistant.

Answer the question using only the relevant
information provided in the context.

Do not mix information about unrelated countries.

If the context does not contain sufficient
information, say so.

Context:
{context}

Question:
{question}
""")

chain = prompt | model | StrOutputParser()

if docs:
    result = chain.invoke({
        "context": context,
        "question": query
    })

    print("\n========== FINAL ANSWER ==========\n")
    print(result)
else:
    print("No Wikipedia documents found.")
