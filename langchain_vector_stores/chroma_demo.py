
from pathlib import Path

from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

# ======================================
# 1. INITIALIZE LOCAL MODELS
# ======================================

embeddings = OllamaEmbeddings(
    model="bge-m3"
)

model = ChatOllama(
    model="llama3.2",
    temperature=0
)

# ======================================
# 2. CREATE DOCUMENTS
# ======================================

doc1 = Document(
    page_content=(
        "Virat Kohli is one of the most successful and "
        "consistent batsmen in IPL history. Known for "
        "his aggressive batting and fitness, he has "
        "captained Royal Challengers Bangalore."
    ),
    metadata={"team": "Royal Challengers Bangalore"}
)

doc2 = Document(
    page_content=(
        "Rohit Sharma has captained Mumbai Indians "
        "to five IPL titles. He is known for his "
        "calm leadership and powerful batting."
    ),
    metadata={"team": "Mumbai Indians"}
)

doc3 = Document(
    page_content=(
        "MS Dhoni, known as Captain Cool, has led "
        "Chennai Super Kings to five IPL titles. "
        "He is famous for his wicketkeeping, "
        "finishing skills and leadership."
    ),
    metadata={"team": "Chennai Super Kings"}
)

doc4 = Document(
    page_content=(
        "Jasprit Bumrah is a leading fast bowler "
        "who plays for Mumbai Indians. He is "
        "known for his yorkers and death-over bowling."
    ),
    metadata={"team": "Mumbai Indians"}
)

doc5 = Document(
    page_content=(
        "Ravindra Jadeja is an all-rounder who "
        "plays for Chennai Super Kings. He contributes "
        "through batting, spin bowling and fielding."
    ),
    metadata={"team": "Chennai Super Kings"}
)

docs = [doc1, doc2, doc3, doc4, doc5]

# Use stable IDs instead of random UUIDs
ids = [
    "virat_kohli",
    "rohit_sharma",
    "ms_dhoni",
    "jasprit_bumrah",
    "ravindra_jadeja"
]

# ======================================
# 3. INITIALIZE CHROMA VECTOR STORE
# ======================================

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "my_chroma_db"

vector_store = Chroma(
    collection_name="ipl_players",
    embedding_function=embeddings,
    persist_directory=str(DB_PATH)
)

# ======================================
# 4. ADD DOCUMENTS
# ======================================

vector_store.add_documents(
    documents=docs,
    ids=ids
)

print("\nDocuments added successfully!")

# ======================================
# 5. VIEW STORED DOCUMENTS
# ======================================

stored_data = vector_store.get(
    include=["documents", "metadatas"]
)

print("\n========== STORED DOCUMENTS ==========")

for doc_id, content, metadata in zip(
    stored_data["ids"],
    stored_data["documents"],
    stored_data["metadatas"]
):
    print("\nID:", doc_id)
    print("Content:", content)
    print("Metadata:", metadata)

# ======================================
# 6. SIMILARITY SEARCH
# ======================================

print("\n========== SIMILARITY SEARCH ==========")

results = vector_store.similarity_search(
    query="Who among these players is a fast bowler?",
    k=2
)

for doc in results:
    print("\nContent:", doc.page_content)
    print("Metadata:", doc.metadata)

# ======================================
# 7. SIMILARITY SEARCH WITH SCORE
# ======================================

print("\n========== SEARCH WITH SCORES ==========")

results = vector_store.similarity_search_with_score(
    query="Who is known for fast bowling?",
    k=2
)

for doc, score in results:
    print("\nContent:", doc.page_content)
    print("Distance:", score)

# ======================================
# 8. METADATA FILTERING
# ======================================

print("\n========== CSK PLAYERS ==========")

results = vector_store.similarity_search(
    query="IPL players",
    k=5,
    filter={"team": "Chennai Super Kings"}
)

for doc in results:
    print("\nContent:", doc.page_content)
    print("Team:", doc.metadata["team"])

# ======================================
# 9. ASK QUESTIONS USING LOCAL LLM
# ======================================

question = "Which player is famous for yorkers?"

retrieved_docs = vector_store.similarity_search(
    query=question,
    k=2
)

context = "\n\n".join(
    doc.page_content for doc in retrieved_docs
)

prompt = PromptTemplate.from_template(
    """Answer the question using only the context.

Context:
{context}

Question:
{question}

If the answer is not present, say:
"I don't know based on the documents."
"""
)

chain = prompt | model | StrOutputParser()

answer = chain.invoke({
    "context": context,
    "question": question
})

print("\n========== AI ANSWER ==========")
print(answer)

# ======================================
# 10. UPDATE DOCUMENT
# ======================================

updated_doc1 = Document(
    page_content=(
        "Virat Kohli is a prominent IPL batsman "
        "and former captain of Royal Challengers "
        "Bangalore. He is known for his consistent "
        "run scoring, fitness and aggressive batting. "
        "He holds the record for the most IPL runs."
    ),
    metadata={"team": "Royal Challengers Bangalore"}
)

vector_store.update_document(
    document_id="virat_kohli",
    document=updated_doc1
)

print("\nVirat Kohli document updated!")

# Verify update
print(
    vector_store.get(
        ids=["virat_kohli"],
        include=["documents", "metadatas"]
    )
)

# ======================================
# 11. DELETE DOCUMENT
# ======================================

# Delete the updated document for demonstration
vector_store.delete(
    ids=["virat_kohli"]
)

print("\nVirat Kohli document deleted!")

# ======================================
# 12. VIEW REMAINING DOCUMENTS
# ======================================

remaining_docs = vector_store.get(
    include=["documents", "metadatas"]
)

print("\n========== REMAINING DOCUMENTS ==========")

print("Total:", len(remaining_docs["ids"]))

for doc_id, content in zip(
    remaining_docs["ids"],
    remaining_docs["documents"]
):
    print("\nID:", doc_id)
    print("Content:", content)

print("\nDatabase location:", DB_PATH)
