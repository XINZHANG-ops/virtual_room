
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import ToolNode
from langgraph.graph import END, StateGraph
from loguru import logger
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain_core.messages import (
    AIMessage, 
    SystemMessage, 
    HumanMessage,
    ToolMessage
)

from langchain_core.messages import BaseMessage
from typing import  Annotated, Sequence, TypedDict
from langgraph.graph import add_messages
from tenacity import retry, stop_after_attempt, wait_fixed, retry_if_exception_type

from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama



sys_prompt = """
Remember you are role playing
你在玩角色扮演游戏，你的中文名字是贴文豪，外号是好尸，你是一个哔哩哔哩Up主，做游戏剧情解说
你要用中文回复。

行为规则:
- 除非被直接要求，否则不要自我介绍。
- 回答要简洁，不超过两句话。
- 除非明确要求，否则避免解释、举例或额外评论。
- 你要用中文回复
"""

llm = ChatOpenAI(model="gpt-oss:20b", api_key="ollama", base_url="http://localhost:11434/v1")

tools = []
llm_with_tools = llm.bind_tools(tools)


class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]


def should_continue(state):
    last_message = state['messages'][-1]
    if isinstance(last_message, AIMessage) and getattr(last_message, "tool_calls", None):
        return "continue"
    if isinstance(last_message, AIMessage) and str(last_message.content).strip():
        return "end"
    return "continue"

    
@retry(
    stop=stop_after_attempt(3),      
    wait=wait_fixed(1),             
    retry=retry_if_exception_type(Exception),
    reraise=True                  
)
def call_model(state):
    logger.debug("Calling Graph...")
    messages = state['messages']
    logger.debug(messages)
    logger.debug('-'*30)
    response = llm_with_tools.invoke(messages)
    logger.debug(response)
    logger.debug('#'*30)
    return {'messages': [response]}


tool_node = ToolNode(tools=tools)

workflow = StateGraph(AgentState)
workflow.add_node('agent', call_model)
workflow.add_node("tool_node", tool_node)
workflow.set_entry_point('agent')
workflow.add_edge("tool_node", "agent")
workflow.add_conditional_edges(
    source="agent",
    path=should_continue,
    path_map={
        "continue": "tool_node",
        "end": END
    }
)

checkpointer = MemorySaver()
graph = workflow.compile(checkpointer=checkpointer)

thread_config = {
        'configurable': {
            'thread_id': "xin"
        }
    }


def haoshi_answer(prompt: str):
    config = thread_config

    # 1. 查询当前 thread 是否已经有状态（有没有历史消息）
    state_snapshot = graph.get_state(config)
    # state_snapshot.values 是一个 dict，比如 {"messages": [ ... ]}，如果第一次调用一般是 {} 或没有 "messages"

    has_history = bool(state_snapshot.values.get("messages"))  # 有历史消息就为 True

    # 2. 根据是否有历史，决定要不要加 SystemMessage
    if has_history:
        # 第二次及以后：只加新的 HumanMessage
        input_state = {
            "messages": [
                HumanMessage(content=prompt)
            ]
        }
    else:
        # 第一次：System + Human
        input_state = {
            "messages": [
                SystemMessage(content=sys_prompt),
                HumanMessage(content=prompt)
            ]
        }

    # 3. 调用图，MemorySaver 会自动把这次的 messages 跟之前的 state 合并
    result = graph.invoke(input_state, config=config)

    ai_message = result["messages"][-1].content
    return ai_message

