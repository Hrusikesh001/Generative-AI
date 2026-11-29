
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate

from langchain_classic.retrievers.contextual_compression import (
    ContextualCompressionRetriever
)
from langchain_classic.retrievers.document_compressors import (
    LLMChainExtractor
)
from langchain_classic.retrievers.document_compressors.chain_extract import (
    NoOutputParser
)


# ==========================================
# 1. CREATE SAMPLE DOCUMENTS
# ==========================================

docs = [
    Document(
        page_content=(
            "The Grand Canyon is one of the most visited natural "
            "wonders in the world. "
            "Photosynthesis is the process by which green plants "
            "convert sunlight into chemical energy. "
            "Millions of tourists travel to see the canyon every year. "
            "Its rocks date back millions of years."
        ),
        metadata={"source": "Doc1"}
    ),

    Document(
        page_content=(
            "In medieval Europe, castles were built primarily "
            "for defense. "
            "The chlorophyll in plant cells captures sunlight "
            "during photosynthesis. "
            "Knights wore metal armor. "
            "Siege weapons were used during battles."
        ),
        metadata={"source": "Doc2"}
    ),

    Document(
        page_content=(
            "Basketball was invented by James Naismith "
            "in the late 19th century. "
            "It was originally played with a soccer ball "
            "and peach baskets. "
            "The NBA is now a global league."
        ),
        metadata={"source": "Doc3"}
    ),

    Document(
        page_content=(
            "The history of cinema began in the late 1800s. "
            "Silent films were among the earliest forms. "
            "Photosynthesis does not occur in animal cells. "
            "Modern filmmaking involves CGI and sound design."
        ),
        metadata={"source": "Doc4"}
    )
]


# ==========================================
# 2. INITIALIZE LOCAL EMBEDDING MODEL
# ==========================================

embedding_model = OllamaEmbeddings(
    model="bge-m3"
)


# ==========================================
# 3. CREATE FAISS VECTOR STORE
# ==========================================

vectorstore = FAISS.from_documents(
    documents=docs,
    embedding=embedding_model
)


# ==========================================
# 4. CREATE BASE RETRIEVER
# ==========================================

base_retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4}
)


# ==========================================
# 5. INITIALIZE LOCAL LLM
# ==========================================

llm = ChatOllama(
    model="llama3.2",
    temperature=0
)

# If llama3.2 continues rejecting relevant text,
# try: model="gemma3:4b"


# ==========================================
# 6. CUSTOM COMPRESSION PROMPT
# ==========================================

compression_prompt = PromptTemplate(
    input_variables=["question", "context"],
    template="""
You are an information extraction system.

Your task is to copy sentences from a document
that contain information relevant to the question.

Example:

Question:
What is photosynthesis?

Document:
Football is a popular sport.
Photosynthesis is how plants use sunlight to make food.
Many people watch football.

Answer:
Photosynthesis is how plants use sunlight to make food.

Now process the following document.

Question:
{question}

Document:
{context}

Rules:
1. Extract all relevant sentences.
2. Copy sentences exactly as written.
3. Do not change or summarize the original text.
4. Do not include unrelated sentences.
5. Do not add explanations or headings.
6. If no information is relevant, return exactly NO_OUTPUT.

Answer:
""",
    output_parser=NoOutputParser()
)


# ==========================================
# 7. CREATE LLM DOCUMENT COMPRESSOR
# ==========================================

compressor = LLMChainExtractor.from_llm(
    llm=llm,
    prompt=compression_prompt
)


# ==========================================
# 8. CREATE CONTEXTUAL COMPRESSION RETRIEVER
# ==========================================

compression_retriever = ContextualCompressionRetriever(
    base_retriever=base_retriever,
    base_compressor=compressor
)


# ==========================================
# 9. DEFINE QUERY
# ==========================================

query = "What is photosynthesis?"


# ==========================================
# 10. NORMAL RETRIEVAL
# ==========================================

normal_results = base_retriever.invoke(query)

print("\n========== NORMAL RETRIEVAL ==========")

for i, doc in enumerate(normal_results, start=1):
    print(f"\n--- Result {i} ---")
    print("Source:", doc.metadata.get("source"))
    print("Content:", doc.page_content)


# ==========================================
# 11. DEBUG COMPRESSION OUTPUT
# ==========================================

print("\n========== DEBUG EXTRACTION ==========")

if normal_results:
    debug_result = compressor.llm_chain.invoke({
        "question": query,
        "context": normal_results[0].page_content
    })

    print("First document:", normal_results[0].metadata)
    print("Extractor result:", repr(debug_result))


# ==========================================
# 12. COMPRESSED RETRIEVAL
# ==========================================

compressed_results = compression_retriever.invoke(query)

print("\n========== COMPRESSED RETRIEVAL ==========")

if not compressed_results:
    print("No compressed documents returned.")

else:
    for i, doc in enumerate(compressed_results, start=1):
        print(f"\n--- Result {i} ---")
        print("Source:", doc.metadata.get("source"))
        print("Content:", doc.page_content)


# ==========================================
# 13. COMPARE RESULTS
# ==========================================

original_length = sum(
    len(doc.page_content)
    for doc in normal_results
)

compressed_length = sum(
    len(doc.page_content)
    for doc in compressed_results
)

print("\n========== COMPARISON ==========")

print("Original documents:", len(normal_results))
print("Compressed documents:", len(compressed_results))

print("Original characters:", original_length)
print("Compressed characters:", compressed_length)

if original_length > 0:
    reduction = (
        (original_length - compressed_length)
        / original_length
    ) * 100

    print(f"Text reduction: {reduction:.2f}%")

    if not compressed_results:
        print("Warning: No usable information was extracted.")

print("\nProgram completed successfully!")
