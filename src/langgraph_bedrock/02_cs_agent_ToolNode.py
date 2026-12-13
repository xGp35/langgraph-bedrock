"""The same customer-support agent, written the current LangGraph way.

Instead of one node that runs the tool by hand, the graph has two nodes and a loop:

    START -> agent --(tool calls?)--> tools -> agent -> ... -> END
                   `--(no tool calls)--> END

ToolNode runs whatever tools the model asked for; tools_condition routes.
The loop also handles multiple or chained tool calls with no extra code.

Run on EC2:  uv run python src/langgraph_bedrock/02_cs_agent_ToolNode.py
"""

import os
from typing import Annotated, TypedDict

from langchain_aws import ChatBedrockConverse
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

MODEL_ID = os.getenv("BEDROCK_MODEL_ID", "us.anthropic.claude-sonnet-5")
REGION = os.getenv("AWS_REGION", "us-east-1")


@tool
def cancel_order(order_id: str) -> str:
    """Cancel an order that hasn't shipped."""
    # (Here you'd call your real backend API)
    return f"Order {order_id} has been cancelled."


TOOLS = [cancel_order]


class State(TypedDict):
    order: dict
    messages: Annotated[list[AnyMessage], add_messages]


# No temperature: Sonnet 5 on Bedrock doesn't accept it (the book's temperature=0 is ignored).
llm_with_tools = ChatBedrockConverse(model=MODEL_ID, region_name=REGION).bind_tools(TOOLS)


def agent(state: State) -> dict:
    """One LLM call. Either answers or asks for tools; the graph decides what's next."""
    order = state.get("order") or {"order_id": "UNKNOWN"}
    prompt = f"""You are an ecommerce support agent.
ORDER ID: {order['order_id']}
If the customer asks to cancel, call cancel_order(order_id)
and then send a simple confirmation.
Otherwise, just respond normally."""
    # The system prompt is added per call, not stored in state.
    return {"messages": [llm_with_tools.invoke([SystemMessage(prompt)] + state["messages"])]}


def construct_graph():
    g = StateGraph(State)  # ty: ignore[invalid-argument-type]
    g.add_node("agent", agent)
    g.add_node("tools", ToolNode(TOOLS))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", tools_condition)  # -> "tools" or END
    g.add_edge("tools", "agent")  # after tools run, let the model respond
    return g.compile()


graph = construct_graph()


def show(msg: AnyMessage) -> None:
    calls = getattr(msg, "tool_calls", None)
    extra = f"  -> tool_calls={[(c['name'], c['args']) for c in calls]}" if calls else ""
    print(f"{msg.type}: {msg.text}{extra}")


if __name__ == "__main__":
    example_order = {"order_id": "A12345"}

    for question in ["Please cancel my order A12345.", "When will my order arrive?"]:
        print(f"\n=== {question}")
        result = graph.invoke({"order": example_order, "messages": [HumanMessage(question)]})
        for msg in result["messages"]:
            show(msg)
