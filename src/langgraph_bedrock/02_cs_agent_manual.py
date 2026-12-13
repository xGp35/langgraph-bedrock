"""Book's customer-support agent, fixed for current LangChain/LangGraph and Bedrock.

Same shape as the book: a single node that calls the LLM, runs the tool by hand,
then calls the LLM again to write the confirmation.

Run on EC2:  uv run python src/langgraph_bedrock/02_cs_agent_manual.py
"""

import os
from typing import Annotated, TypedDict

from langchain_aws import ChatBedrockConverse
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

MODEL_ID = os.getenv("BEDROCK_MODEL_ID", "us.anthropic.claude-sonnet-5")
REGION = os.getenv("AWS_REGION", "us-east-1")


# -- 1) Define our single business tool
@tool
def cancel_order(order_id: str) -> str:
    """Cancel an order that hasn't shipped."""
    # (Here you'd call your real backend API)
    return f"Order {order_id} has been cancelled."


# State must be a TypedDict (the book passed a dict). `add_messages` appends new
# messages to the conversation instead of overwriting it.
class State(TypedDict):
    order: dict
    messages: Annotated[list[AnyMessage], add_messages]


# No temperature: Sonnet 5 on Bedrock doesn't accept it (the book's temperature=0 is ignored).
llm = ChatBedrockConverse(model=MODEL_ID, region_name=REGION)
# The book never told the model about the tool, so it could never call it.
llm_with_tools = llm.bind_tools([cancel_order])


# -- 2) The agent "brain": invoke LLM, run tool, then invoke LLM again
def call_model(state: State) -> dict:
    order = state.get("order") or {"order_id": "UNKNOWN"}

    # System prompt tells the model exactly what to do
    prompt = f"""You are an ecommerce support agent.
ORDER ID: {order['order_id']}
If the customer asks to cancel, call cancel_order(order_id)
and then send a simple confirmation.
Otherwise, just respond normally."""

    full = [SystemMessage(prompt)] + state["messages"]

    # 1st LLM pass: decides whether to call our tool  (book: ChatOpenAI(...)(full))
    first = llm_with_tools.invoke(full)
    out = [first]

    if first.tool_calls:
        # Run every requested call: Bedrock rejects a tool call without a result.
        for tc in first.tool_calls:
            result = cancel_order.invoke(tc["args"])  # book: cancel_order(**tc["args"])
            out.append(ToolMessage(content=result, tool_call_id=tc["id"]))

        # 2nd LLM pass: generate the final confirmation text. Still uses the
        # tool-bound model: Bedrock requires the tool config whenever the
        # history contains tool calls.
        second = llm_with_tools.invoke(full + out)
        out.append(second)

    return {"messages": out}


# -- 3) Wire it all up in a StateGraph
def construct_graph():
    g = StateGraph(State)  # ty: ignore[invalid-argument-type]
    g.add_node("assistant", call_model)
    g.add_edge(START, "assistant")  # book: g.set_entry_point("assistant")
    g.add_edge("assistant", END)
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
