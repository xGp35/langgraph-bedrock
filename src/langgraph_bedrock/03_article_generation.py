from langgraph.graph import StateGraph, START, END
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from typing import TypedDict
import os

# load_dotenv()

# model = ChatGroq(model="llama3-8b-8192")
# Bedrock requires an inference profile ID (us./global. prefix) for these models.
MODEL_ID = os.getenv("BEDROCK_MODEL_ID", "us.anthropic.claude-sonnet-5")
REGION = os.getenv("AWS_REGION", "us-east-1")
model = ChatBedrockConverse(model=MODEL_ID, region_name=REGION, max_tokens=50000)

class BlogState(TypedDict):
    title: str
    outline: str
    content: str

def create_outline(state: BlogState) -> BlogState:
    title = state['title']
    prompt = f"Create a detailed outline for a blog titled: '{title}'."
    outline = model.invoke(prompt).content
    state['outline'] = outline
    return state

def create_blog(state: BlogState) -> BlogState:
    title = state['title']
    outline = state['outline']
    prompt = f"Write a detailed blog post on '{title}' using the following outline\n{outline}"
    blog = model.invoke(prompt).content
    state['content'] = blog
    return state

graph = StateGraph(BlogState)

graph.add_node("create_outline", create_outline)
graph.add_node("create_blog", create_blog)
graph.add_edge(START, "create_outline")
graph.add_edge("create_outline", "create_blog")
graph.add_edge("create_blog", END)
workflow = graph.compile()

result = workflow.invoke({"title":"You have to go through this alone"})
print(result['content'])