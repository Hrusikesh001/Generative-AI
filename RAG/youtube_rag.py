
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate

video_id = "Gfr50f6ZBvo"

try:
    transcript_list = YouTubeTranscriptApi().fetch(
        video_id, languages=["en"]
    )

    transcript = " ".join(chunk.text for chunk in transcript_list)
    print(transcript)

except TranscriptsDisabled:
    print("No captions available for this video.")
    raise SystemExit(1)


print(transcript_list)


# Text Splitting

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.create_documents([transcript])

print(len(chunks))

if len(chunks) > 100:
    print(chunks[100])


# Embedding and Vector Store

embeddings = OllamaEmbeddings(model="bge-m3")

vector_store = FAISS.from_documents(chunks, embeddings)

print(vector_store.index_to_docstore_id)

doc_id = vector_store.index_to_docstore_id[0]

print(vector_store.get_by_ids([doc_id]))


# Retriever

retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4}
)

print(retriever)

print(retriever.invoke("What is deepmind"))


# Local LLM

llm = ChatOllama(
    model="llama3.2",
    temperature=0.2
)


# Prompt Template

prompt = PromptTemplate(
    template="""
      You are a helpful assistant.
      Answer ONLY from the provided transcript context.
      If the context is insufficient, just say you don't know.

      {context}
      Question: {question}
    """,
    input_variables=["context", "question"]
)


# Retrieval and Augmentation

question = "is the topic of nuclear fusion discussed in this video? if yes then what was discussed"

retrieved_docs = retriever.invoke(question)

print(retrieved_docs)

context_text = "\n\n".join(
    doc.page_content for doc in retrieved_docs
)

print(context_text)

final_prompt = prompt.invoke({
    "context": context_text,
    "question": question
})

print(final_prompt)


# Generation

answer = llm.invoke(final_prompt)

print(answer.content)


# Creating RAG Chain using LCEL

from langchain_core.runnables import (
    RunnableParallel,
    RunnablePassthrough,
    RunnableLambda
)

from langchain_core.output_parsers import StrOutputParser


def format_docs(retrieved_docs):
    context_text = "\n\n".join(
        doc.page_content for doc in retrieved_docs
    )
    return context_text


parallel_chain = RunnableParallel({
    "context": retriever | RunnableLambda(format_docs),
    "question": RunnablePassthrough()
})

print(parallel_chain.invoke("who is Demis"))


# Output Parser

parser = StrOutputParser()


# Main Chain

main_chain = parallel_chain | prompt | llm | parser

print(main_chain.invoke("Can you summarize the video"))
