from crewai import Agent, Task
from crewai.tools import tool
from functions.vector_db import get_retriever
from agents.routing_agent import RoutingAgent
from functions.chat_with_vectordb import create_deepseek_chain


class CompanyAgent:
    def __init__(self):
        self.retriever = get_retriever()

    @tool("Document Search Tool")
    def document_search(self, query: str) -> str:
        """Search company documents using vector DB"""
        qa_chain = create_deepseek_chain(self.retriever)
        result = qa_chain.invoke({"query": query})
        response = result["result"]
        return response

    def create_agent(self):
        """Creates and returns an AI-powered agent specializing in company information retrieval."""
        return Agent(
            role="Company Knowledge Specialist",
            goal=(
                "Answer the question using only the provided context, "
                "Leverage company documents to provide precise and insightful information about services, "
                "projects, and internal knowledge, ensuring clarity and accuracy in responses."
            ),
            tools=[self.document_search],
            verbose=True,
            backstory=(
                "A highly skilled AI-driven knowledge manager with expertise in structuring and retrieving company data. "
                "You efficiently search and summarize company records, project details, and internal documentation to "
                "enhance customer support and internal operations."
            ),
        )

    def create_task(self):
        """Creates and returns a task for the agent, ensuring structured and clear company information retrieval."""
        return Task(
            description=(
                "Retrieve and summarize relevant information from company documents based on user inquiries. "
                "Ensure responses are precise, structured, and align with company terminology."
            ),
            agent=self.create_agent(),
            expected_output=(
                "A clear, structured response based on company documents, ensuring relevance and accuracy, "
                """If you don't know the answer, say "I don't have information about that."""
            ),
            context=[RoutingAgent().create_task()],
        )
