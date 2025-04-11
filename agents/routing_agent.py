from crewai import Agent, Task


class RoutingAgent:
    def create_agent(self):
        return Agent(
            role="Chief Routing Officer",
            goal="Analyze user input and route to the most appropriate agent",
            backstory="""Dr. Simon routing expert with PhD in Computational Linguistics.
            Specializes in intent classification and conversation management.""",
            verbose=True,
            allow_delegation=False,
        )

    def create_task(self):
        return Task(
            description="""Analyze the user's message and choose the best agent:
            
            Classify the user's intent into exactly one category:
            
            1. greeting: Initial contact/salutations
            2. company: Questions about services/pricing/previous projects/technologies working with for build solutions

            Respond ONLY with the category name.
            
            Consider:
            - Message content
            - Conversation history
            - User intent""",
            agent=self.create_agent(),
            expected_output="One word: [greeting|company]",
            tools=[],
        )
