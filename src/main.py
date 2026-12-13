from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from typing import Literal
from pydantic import BaseModel, Field
from langchain_core.prompts import PromptTemplate
from scraper_agent import search_job_postings
from langchain.agents import create_agent

# take the prompt from the user via terminal
# push the prompt to the LLM
# LLM will call scraper tool to get job postings
# LLM will call tailor agent to create custom resumes
# LLM will call application agent to apply

load_dotenv()

class Job(BaseModel):
    domain: str = Field(default="Software Engineer")
    type: Literal["fulltime", "parttime", "internship", "contract"] = "fulltime"
    hours_old: str = Field(default=24, description="Only jobs posted within this many hours")
    location: str = Field(default ="United states")

print("Please enter your criteria: ")
domain = input("Please enter your domain: ")
type = input("Please enter the type of job you are looking for: ")
hours_old = input("Please enter the duration: ")
location = input("Which location do you prefer?")


prompt = PromptTemplate(template="Find the {type} {domain} jobs on Linkedin/Handshake posted within last {hours_old} hours in this {location} location. Do not ask any counter questions, remote jobs are also fine. Just search with the given parameters and return results",
                        name="prompt",input_variables=["type", "domain", "hours_old", "location"],)

model = ChatOpenAI(model="gpt-6-luna")

agent = create_agent(model=model,
                     tools=[search_job_postings],
                     system_prompt="You are a job search assistant. Use the search_job_postings tool to find job postings that match the user's criteria.")

user_message = prompt.format(type=type, domain=domain,  hours_old=hours_old, location=location)
response = agent.invoke({"messages": [{"role": "user", "content": user_message}]})
print(response["messages"][-1].content[-1]["text"])