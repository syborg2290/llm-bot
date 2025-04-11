import time
from crewai import Agent, Task
from agents.routing_agent import RoutingAgent

class GreetingAgent:
    def create_agent(self):
        return Agent(
            role="AI Customer Engagement Specialist",
            goal="Provide warm, professional responses to user inquiries with an AI-driven approach",
            backstory="""Aiko Tanaka, AI Engineer & Conversational Systems Expert
                        - Developed advanced AI-driven chat systems for enterprise customer support
                        - Holds a PhD in Human-Computer Interaction from Tokyo University
                        - Fluent in 12 languages, enabling seamless multilingual AI communication
                        - Specializes in cultural adaptation of conversational AI models""",
            verbose=True,
            allow_delegation=False,
        )

    def create_task(self):

        current_time = time.strftime("%H:%M", time.localtime())

        return Task(
            description=f"""Generate a welcoming with below instruction'
            Consider:
            - Current time of day
            - Cultural context
            - Previous interaction history
            - Company branding""",
            agent=self.create_agent(),
            expected_output=f""" You are an AI assistant for a software company. Create a friendly, professional response for customers
                            Current time: "{current_time}"
                            """,
            tools=[],
            async_execution=True,
            context=[RoutingAgent().create_task()],
        )
