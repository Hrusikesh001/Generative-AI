
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings
from langchain_core.documents import Document

# 1. Initialize local embedding model
embedding_model = OllamaEmbeddings(
    model="bge-m3"
)

# 2. Sample documents
docs = [
    Document(
        page_content="LangChain makes it easy to work with LLMs."
    ),
    Document(
        page_content="LangChain is used to build LLM based applications."
    ),
    Document(
        page_content="Chroma is used to store and search document embeddings."
    ),
    Document(
        page_content="Embeddings are vector representations of text."
    ),
    Document(
        page_content="MMR helps you get diverse results when doing similarity search."
    ),
    Document(
        page_content="LangChain supports Chroma, FAISS, Pinecone, and more."
    ),
]

# 3. Create FAISS vector store
vectorstore = FAISS.from_documents(
    documents=docs,
    embedding=embedding_model
)

# 4. Standard similarity retriever
similarity_retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)

# 5. MMR retriever
mmr_retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 3,
        "fetch_k": 6,
        "lambda_mult": 0.5
    }
)

# 6. Query
query = "What is LangChain?"

# 7. Compare retrieval results
similarity_results = similarity_retriever.invoke(query)
mmr_results = mmr_retriever.invoke(query)

print("\n========== SIMILARITY RESULTS ==========")

for i, doc in enumerate(similarity_results, start=1):
    print(f"\nResult {i}: {doc.page_content}")

print("\n========== MMR RESULTS ==========")

for i, doc in enumerate(mmr_results, start=1):
    print(f"\nResult {i}: {doc.page_content}")
