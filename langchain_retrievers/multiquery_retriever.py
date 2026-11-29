
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.documents import Document
from langchain_classic.retrievers.multi_query import MultiQueryRetriever

# ===================================
# 1. INITIALIZE LOCAL MODELS
# ===================================

embedding_model = OllamaEmbeddings(
    model="bge-m3"
)

model = ChatOllama(
    model="llama3.2",
    temperature=0
)

# ===================================
# 2. CREATE SAMPLE DOCUMENTS
# ===================================

all_docs = [
    Document(
        page_content="Regular walking supports heart health and emotional well-being.",
        metadata={"source": "H1"}
    ),
    Document(
        page_content="Leafy greens and fruits provide important vitamins and minerals.",
        metadata={"source": "H2"}
    ),
    Document(
        page_content="Deep sleep supports physical recovery and emotional regulation.",
        metadata={"source": "H3"}
    ),
    Document(
        page_content="Mindfulness and controlled breathing can help manage stress.",
        metadata={"source": "H4"}
    ),
    Document(
        page_content="Drinking enough water supports hydration and normal body functions.",
        metadata={"source": "H5"}
    ),
    Document(
        page_content="Solar energy systems can help homes generate electricity.",
        metadata={"source": "I1"}
    ),
    Document(
        page_content="Python is a popular programming language for software development.",
        metadata={"source": "I2"}
    ),
    Document(
        page_content="Photosynthesis allows plants to convert sunlight into chemical energy.",
        metadata={"source": "I3"}
    ),
    Document(
        page_content="The 2022 FIFA World Cup was held in Qatar.",
        metadata={"source": "I4"}
    ),
    Document(
        page_content="Black holes have strong gravitational fields that affect spacetime.",
        metadata={"source": "I5"}
    ),
]

# ===================================
# 3. CREATE FAISS VECTOR STORE
# ===================================

vectorstore = FAISS.from_documents(
    documents=all_docs,
    embedding=embedding_model
)

# ===================================
# 4. CREATE SIMILARITY RETRIEVER
# ===================================

similarity_retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 5}
)

# ===================================
# 5. CREATE MULTIQUERY RETRIEVER
# ===================================

multiquery_retriever = MultiQueryRetriever.from_llm(
    retriever=vectorstore.as_retriever(
        search_kwargs={"k": 5}
    ),
    llm=model,
    include_original=True
)

# ===================================
# 6. DEFINE QUERY
# ===================================

query = "How to improve energy levels and maintain balance?"

# ===================================
# 7. RETRIEVE RESULTS
# ===================================

similarity_results = similarity_retriever.invoke(query)

multiquery_results = multiquery_retriever.invoke(query)

# ===================================
# 8. DISPLAY RESULTS
# ===================================

print("\n========== SIMILARITY SEARCH ==========")

for i, doc in enumerate(similarity_results, start=1):
    print(f"\n--- Result {i} ---")
    print("Source:", doc.metadata["source"])
    print("Content:", doc.page_content)

print("\n========== MULTIQUERY SEARCH ==========")

for i, doc in enumerate(multiquery_results, start=1):
    print(f"\n--- Result {i} ---")
    print("Source:", doc.metadata["source"])
    print("Content:", doc.page_content)

print("\n========== COMPARISON ==========")

print("Similarity Results:", len(similarity_results))
print("MultiQuery Results:", len(multiquery_results))
