"""Smoke test: a one-node LangGraph graph that calls Claude on AWS Bedrock.

Run on the LZ DA EC2 instance (Bedrock is only reachable there):
    uv run langgraph-bedrock
"""

import os
from typing import Annotated, TypedDict

from langchain_aws import ChatBedrockConverse
from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

# Bedrock requires an inference profile ID (us./global. prefix) for these models.
MODEL_ID = os.getenv("BEDROCK_MODEL_ID", "us.anthropic.claude-sonnet-5")
REGION = os.getenv("AWS_REGION", "us-east-1")


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


llm = ChatBedrockConverse(model=MODEL_ID, region_name=REGION, max_tokens=256)


def chatbot(state: State) -> dict:
    return {"messages": [llm.invoke(state["messages"])]}


def build_graph():
    graph = StateGraph(State)
    graph.add_node("chatbot", chatbot)
    graph.add_edge(START, "chatbot")
    graph.add_edge("chatbot", END)
    return graph.compile()


def main() -> None:
    app = build_graph()
    result = app.invoke(
        {"messages": [HumanMessage("In one sentence: what is LangGraph?")]}
    )
    print(f"[{MODEL_ID} @ {REGION}]")
    print(result["messages"][-1].content)
