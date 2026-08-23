import os
from typing import cast
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage, BaseMessage

load_dotenv()


class RAG:
    """Retrieval Augmented Generation for question answering."""

    def __init__(self, vector_store, temperature: float = 0.7):
        """
        Initialize the RAG system.

        Args:
            vector_store: Vector store instance
            temperature: Model temperature for response generation
        """
        self.vector_store = vector_store
        self.model = ChatOpenAI(model_name="gpt-3.5-turbo")
        

    def generate_answer(self, query: str, k: int = 4) -> str:
        """
        Generate an answer to a query using RAG.

        Args:
            query: User query
            k: Number of top documents to retrieve

        Returns:
            Generated answer
        """

        # Retrieve relevant documents
        docs = self.vector_store.similarity_search(query, k=k)

        if not docs:
            return (
                "No relevant information found. "
                "Please try a different question or upload documents."
            )

        # Format context from documents
        context = "\n\n".join(
            [
                f"Document: {doc.metadata.get('source', 'Unknown')}, "
                f"Page: {doc.metadata.get('page', 'Unknown')}\n"
                f"{doc.page_content}"
                for doc in docs
            ]
        )

        # Create prompt
        messages = [
            SystemMessage(
                content=(
                    "You are a helpful assistant that answers questions "
                    "based on the provided documents. Use only the information "
                    "in the documents to answer the question. If the answer "
                    "cannot be found in the documents, say so directly.\n\n"
                    f"Documents:\n{context}"
                )
            ),
            HumanMessage(content=query),
        ]

        # Generate response
        try:
            response = self.model.invoke(messages)

            # LangChain responses normally expose .content
            if hasattr(response, "content"):
                return str(response.content)

            return str(response)

        except Exception as e:
            return f"Error generating response: {str(e)}"