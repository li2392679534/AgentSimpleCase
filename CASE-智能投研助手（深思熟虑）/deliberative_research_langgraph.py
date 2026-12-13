#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
深思熟虑智能体（Deliberative Agent）- 智能投研助手

基于LangGraph实现的深思熟虑型智能体，适用于投资研究场景，能够整合数据，
进行多步骤分析和推理，生成投资观点和研究报告。

核心流程：
1. 感知：收集市场数据和信息
2. 建模：构建内部世界模型，理解市场状态
3. 推理：生成多个候选分析方案并模拟结果
4. 决策：选择最优投资观点并形成报告
5. 报告：生成完整研究报告
"""

import json

# 导入os，用于获取环境变量
import os

# 导入uuid，用于生成唯一ID
import uuid
from datetime import datetime
from typing import Any, Dict, List, Literal, Optional, TypedDict  # noqa: UP035

from langchain_core.output_parsers import (
    JsonOutputParser,  # 导入JsonOutputParser，用于将JSON字符串解析为Python对象
    PydanticOutputParser,  # 导入PydanticOutputParser，用于将Pydantic模型解析为JSON字符串
    StrOutputParser,  # 导入StrOutputParser，用于将字符串解析为Python对象
)

# 导入ChatPromptTemplate，用于构建提示词模板
from langchain_core.prompts import ChatPromptTemplate

# 导入ChatOpenAI，用于创建OpenAI兼容的Chat模型实例
from langchain_openai import ChatOpenAI

# 导入StateGraph，用于构建状态图
from langgraph.graph import END, StateGraph

# 导入BaseModel，用于定义Pydantic模型
from pydantic import BaseModel, Field, field_validator

# ==================== LLM 配置（OpenCode OpenAI 兼容接口） ====================
# 每个进程生成一个稳定的会话 ID，用于 OpenCode 的会话隔离
SESSION_ID = str(uuid.uuid4())
OPENCODE_API_KEY = os.getenv("OPENCODE_API_KEY", "")
OPENCODE_BASE_URL = "https://opencode.ai/inference/go/openai/v1"
MODEL_NAME = "qwen3.8-flash"

if not OPENCODE_API_KEY:
    raise RuntimeError("请先设置环境变量 OPENCODE_API_KEY")

# 创建 LLM 实例（走 OpenAI 兼容协议：base_url + default_headers 传会话头）
llm = ChatOpenAI(
    model=MODEL_NAME,
    api_key=OPENCODE_API_KEY,
    base_url=OPENCODE_BASE_URL,
    default_headers={"x-opencode-session": SESSION_ID},
    # --------------- 此Agent存在大量JSON序列化，过于耗时，暂时关闭 timeout和max_retries ---------------
    # timeout=60, 超时时间
    # max_retries=3, 最大重试次数
)

# 测试模型是否可用
# res = llm.invoke(ChatPromptTemplate.from_template("你好，介绍你自己").format())
# print(res)
# 或使用链式调用
# prompt = ChatPromptTemplate.from_template("你好，介绍你自己")
# chain = prompt | llm
# res = chain.invoke({})
# print(res.content)


# 定义输出模型
class PerceptionOutput(BaseModel):
    """感知阶段输出的市场数据和信息"""

    market_overview: str = Field(..., description="市场概况和最新动态")
    key_indicators: Dict[str, str] = Field(..., description="关键经济和市场指标")
    recent_news: List[str] = Field(..., description="近期重要新闻")
    industry_trends: Dict[str, str] = Field(..., description="行业趋势分析")


class ModelingOutput(BaseModel):
    """建模阶段输出的内部世界模型"""

    market_state: str = Field(..., description="当前市场状态评估")
    economic_cycle: str = Field(..., description="经济周期判断")
    risk_factors: List[str] = Field(..., description="主要风险因素")
    opportunity_areas: List[str] = Field(..., description="潜在机会领域")
    market_sentiment: str = Field(..., description="市场情绪分析")


class ReasoningPlan(BaseModel):
    """推理阶段生成的候选分析方案"""

    plan_id: str = Field(..., description="方案ID")
    hypothesis: str = Field(..., description="投资假设")
    analysis_approach: str = Field(..., description="分析方法")
    expected_outcome: str = Field(..., description="预期结果")
    confidence_level: float = Field(..., description="置信度(0-1)")
    pros: List[str] = Field(..., description="方案优势")
    cons: List[str] = Field(..., description="方案劣势")


class DecisionOutput(BaseModel):
    """决策阶段选择的最优投资观点"""

    selected_plan_id: str = Field(..., description="选中的方案ID")
    investment_thesis: str = Field(..., description="投资论点")
    supporting_evidence: List[str] = Field(..., description="支持证据")
    risk_assessment: str = Field(..., description="风险评估")
    recommendation: str = Field(..., description="投资建议")
    timeframe: str = Field(..., description="时间框架")


# ==================== 结构化输出解析器（启用输出契约） ====================
# 通用 JsonOutputParser() 只保证“能解析成 JSON”，不校验字段和类型；
# PydanticOutputParser 会把模型输出解析成对应的 Pydantic 对象并做校验：
#   1. 字段缺失、类型错误（如 confidence_level 不是 0-1 的浮点数）会在解析阶段直接抛出明确的错误；
#   2. get_format_instructions() 会生成 JSON Schema 说明，注入提示词后能显著提升模型输出结构的稳定性；
#   3. 下游拿到的是有确定结构的对象，可用 .model_dump() 转回 dict 存入状态。
perception_parser = PydanticOutputParser(pydantic_object=PerceptionOutput)
modeling_parser = PydanticOutputParser(pydantic_object=ModelingOutput)
decision_parser = PydanticOutputParser(pydantic_object=DecisionOutput)
# 推理阶段要求模型输出的是“方案数组”，PydanticOutputParser 只校验单个对象，
# 因此这里先用 JsonOutputParser 解析数组，再在 reasoning 节点里用 ReasoningPlan 逐个校验元素。
reasoning_parser = JsonOutputParser()


# 定义智能体状态
class ResearchAgentState(TypedDict):
    """研究智能体的状态"""

    # 输入
    research_topic: str  # 研究主题
    industry_focus: str  # 行业焦点
    time_horizon: str  # 时间范围(短期/中期/长期)

    # 处理状态
    perception_data: Optional[Dict[str, Any]]  # 感知阶段收集的数据
    world_model: Optional[Dict[str, Any]]  # 内部世界模型
    reasoning_plans: Optional[List[Dict[str, Any]]]  # 候选分析方案
    selected_plan: Optional[Dict[str, Any]]  # 选中的最优方案

    # 输出
    final_report: Optional[str]  # 最终研究报告

    # 控制流
    current_phase: Literal["perception", "modeling", "reasoning", "decision", "report"]
    error: Optional[str]  # 错误信息


# 提示模板
PERCEPTION_PROMPT = """你是一个专业的投资研究分析师，请收集和整理关于以下研究主题的市场数据和信息：

研究主题: {research_topic}
行业焦点: {industry_focus}
时间范围: {time_horizon}

请从以下几个方面进行市场感知：
1. 市场概况和最新动态
2. 关键经济和市场指标
3. 近期重要新闻（至少3条）
4. 行业趋势分析（至少针对3个细分领域）

根据你的专业知识和经验，提供尽可能详细和准确的信息。

输出格式要求为JSON，包含以下字段：
- market_overview: 字符串
- key_indicators: 字典，键为指标名称，值为指标值和简要解释
- recent_news: 字符串列表，每项为一条重要新闻
- industry_trends: 字典，键为细分领域，值为趋势分析

{format_instructions}
"""

MODELING_PROMPT = """你是一个资深投资策略师，请根据以下市场数据和信息，构建市场内部模型，进行深度分析：

研究主题: {research_topic}
行业焦点: {industry_focus}
时间范围: {time_horizon}

市场数据和信息:
{perception_data}

请构建一个全面的市场内部模型，包括：
1. 当前市场状态评估
2. 经济周期判断
3. 主要风险因素（至少3个）
4. 潜在机会领域（至少3个）
5. 市场情绪分析

输出格式要求为JSON，包含以下字段：
- market_state: 字符串
- economic_cycle: 字符串
- risk_factors: 字符串列表
- opportunity_areas: 字符串列表
- market_sentiment: 字符串

{format_instructions}
"""

REASONING_PROMPT = """你是一个战略投资顾问，请根据以下市场模型，生成3个不同的投资分析方案：

研究主题: {research_topic}
行业焦点: {industry_focus}
时间范围: {time_horizon}

市场内部模型:
{world_model}

请为每个方案提供：
1. 方案ID（简短标识符）
2. 投资假设
3. 分析方法
4. 预期结果
5. 置信度（0-1之间的小数）
6. 方案优势（至少3点）
7. 方案劣势（至少2点）

这些方案应该有明显的差异，代表不同的投资思路或分析角度。

输出格式要求为JSON数组，每个元素包含以下字段：
- plan_id: 字符串
- hypothesis: 字符串
- analysis_approach: 字符串
- expected_outcome: 字符串
- confidence_level: 浮点数
- pros: 字符串列表
- cons: 字符串列表

{format_instructions}
"""

DECISION_PROMPT = """你是一个投资决策委员会主席，请评估以下候选分析方案，选择最优方案并形成投资决策：

研究主题: {research_topic}
行业焦点: {industry_focus}
时间范围: {time_horizon}

市场内部模型:
{world_model}

候选分析方案:
{reasoning_plans}

请基于方案的假设、分析方法、预期结果、置信度以及优缺点，选择最优的投资方案，并给出详细的决策理由。
你的决策应该综合考虑投资潜力、风险水平和时间框架的匹配度。

输出格式要求为JSON，包含以下字段：
- selected_plan_id: 字符串
- investment_thesis: 字符串
- supporting_evidence: 字符串列表
- risk_assessment: 字符串
- recommendation: 字符串
- timeframe: 字符串

{format_instructions}
"""

REPORT_PROMPT = """你是一个专业的投资研究报告撰写人，请根据以下信息生成一份完整的投资研究报告：

研究主题: {research_topic}
行业焦点: {industry_focus}
时间范围: {time_horizon}

市场数据和信息:
{perception_data}

市场内部模型:
{world_model}

选定的投资决策:
{selected_plan}

请生成一份结构完整、逻辑清晰的投研报告，包括但不限于：
1. 报告标题和摘要
2. 市场和行业背景
3. 核心投资观点
4. 详细分析论证
5. 风险因素
6. 投资建议
7. 时间框架和预期回报

报告应当专业、客观，同时提供足够的分析深度和洞见。
"""


# 第一阶段：感知 - 收集市场数据和信息
def perception(state: ResearchAgentState) -> ResearchAgentState:
    """感知阶段：收集和整理市场数据和信息"""

    print("1. 感知阶段：收集市场数据和信息...")

    try:
        # 准备提示模板，将提示模板转换为ChatPromptTemplate对象
        prompt = ChatPromptTemplate.from_template(PERCEPTION_PROMPT)

        # 构建输入数据
        input_data = {
            "research_topic": state["research_topic"],
            "industry_focus": state["industry_focus"],
            "time_horizon": state["time_horizon"],
            # 注入 PydanticOutputParser 生成的 JSON Schema 说明，约束模型输出结构
            "format_instructions": perception_parser.get_format_instructions(),
        }

        # 调用LLM生成结果
        # --------------- 原本的通用 JSON 解析（不校验字段/类型），保留备查 ---------------
        # 此处语法是LangChain的链式调用，| 是管道符，表示将prompt的结果作为llm的输入，再将llm的结果作为JsonOutputParser的输入，最后返回结果
        # chain = prompt | llm | JsonOutputParser()
        # invoke方法会将input_data作为参数传递给chain并对应到prompt中的{research_topic}，{industry_focus}，{time_horizon}，并返回结果
        # result = chain.invoke(input_data)
        # --------------- 启用输出契约：用 PerceptionOutput 做结构化校验 ---------------
        # 返回的是 PerceptionOutput 对象（字段缺失或类型错误会抛出 OutputParserException）
        chain = prompt | llm | perception_parser
        result = chain.invoke(input_data)

        # 更新状态
        # 解包平铺state,将result赋值给perception_data，将current_phase赋值给current_phase,组成新的字典并返回更新
        # model_dump() 把 Pydantic 对象转回普通 dict，保持状态里的数据结构不变
        return {
            **state,
            "perception_data": result.model_dump(),
            "current_phase": "modeling",
        }
    except Exception as e:
        return {
            **state,
            "error": f"感知阶段出错: {str(e)}",
            "current_phase": "perception",  # 保持在当前阶段
        }


# 第二阶段：建模 - 构建内部世界模型
def modeling(state: ResearchAgentState) -> ResearchAgentState:
    """建模阶段：构建内部世界模型，理解市场状态"""

    print("2. 建模阶段：构建内部世界模型...")

    try:
        # 确保感知数据已存在
        if not state.get("perception_data"):
            return {
                **state,
                "error": "建模阶段缺少感知数据",
                "current_phase": "perception",  # 回到感知阶段
            }

        # 准备提示
        prompt = ChatPromptTemplate.from_template(MODELING_PROMPT)

        # 构建输入
        input_data = {
            "research_topic": state["research_topic"],
            "industry_focus": state["industry_focus"],
            "time_horizon": state["time_horizon"],
            "perception_data": json.dumps(
                state["perception_data"], ensure_ascii=False, indent=2
            ),
            # 注入 PydanticOutputParser 生成的 JSON Schema 说明
            "format_instructions": modeling_parser.get_format_instructions(),
        }

        # 调用LLM
        # --------------- 原本的通用 JSON 解析（不校验字段/类型），保留备查 ---------------
        # chain = prompt | llm | JsonOutputParser()
        # result = chain.invoke(input_data)
        # --------------- 启用输出契约：用 ModelingOutput 做结构化校验 ---------------
        chain = prompt | llm | modeling_parser
        result = chain.invoke(input_data)

        # 更新状态
        # model_dump() 把 Pydantic 对象转回普通 dict
        return {
            **state,
            "world_model": result.model_dump(),
            "current_phase": "reasoning",
        }
    except Exception as e:
        return {
            **state,
            "error": f"建模阶段出错: {str(e)}",
            "current_phase": "modeling",  # 保持在当前阶段
        }


# 第三阶段：推理 - 生成候选分析方案
def reasoning(state: ResearchAgentState) -> ResearchAgentState:
    """推理阶段：生成多个候选分析方案并模拟结果"""

    print("3. 推理阶段：生成候选分析方案...")

    try:
        # 确保世界模型已存在
        if not state.get("world_model"):
            return {
                **state,
                "error": "推理阶段缺少世界模型",
                "current_phase": "modeling",  # 回到建模阶段
            }

        # 准备提示
        prompt = ChatPromptTemplate.from_template(REASONING_PROMPT)

        # 构建输入
        input_data = {
            "research_topic": state["research_topic"],
            "industry_focus": state["industry_focus"],
            "time_horizon": state["time_horizon"],
            "world_model": json.dumps(
                state["world_model"], ensure_ascii=False, indent=2
            ),
            # 注入格式说明（数组元素的字段结构见 ReasoningPlan）
            "format_instructions": reasoning_parser.get_format_instructions(),
        }

        # 调用LLM
        # --------------- 原本的通用 JSON 解析（不校验字段/类型），保留备查 ---------------
        # chain = prompt | llm | JsonOutputParser()
        # result = chain.invoke(input_data)
        # --------------- 启用输出契约 ---------------
        # 提示词要求输出“方案数组”，PydanticOutputParser 只校验单个对象，
        # 因此先用 JsonOutputParser 解析数组，再用 ReasoningPlan 逐个校验元素。
        chain = prompt | llm | reasoning_parser
        raw_plans = chain.invoke(input_data)
        if not isinstance(raw_plans, list):
            raise ValueError(  # noqa: TRY004
                f"推理阶段期望输出 JSON 数组，实际得到: {type(raw_plans).__name__}"
            )
        # 逐个元素做 Pydantic 校验，任一方案字段缺失/类型错误都会在此抛出
        plans = [ReasoningPlan.model_validate(p).model_dump() for p in raw_plans]

        # 更新状态
        return {**state, "reasoning_plans": plans, "current_phase": "decision"}
    except Exception as e:
        return {
            **state,
            "error": f"推理阶段出错: {str(e)}",
            "current_phase": "reasoning",  # 保持在当前阶段
        }


# 第四阶段：决策 - 选择最优方案
def decision(state: ResearchAgentState) -> ResearchAgentState:
    """决策阶段：评估候选方案并选择最优投资观点"""

    print("4. 决策阶段：选择最优投资观点...")

    try:
        # 确保候选方案已存在
        if not state.get("reasoning_plans"):
            return {
                **state,
                "error": "决策阶段缺少候选方案",
                "current_phase": "reasoning",  # 回到推理阶段
            }

        # 准备提示
        prompt = ChatPromptTemplate.from_template(DECISION_PROMPT)

        # 构建输入
        input_data = {
            "research_topic": state["research_topic"],
            "industry_focus": state["industry_focus"],
            "time_horizon": state["time_horizon"],
            "world_model": json.dumps(
                state["world_model"], ensure_ascii=False, indent=2
            ),
            "reasoning_plans": json.dumps(
                state["reasoning_plans"], ensure_ascii=False, indent=2
            ),
            # 注入 PydanticOutputParser 生成的 JSON Schema 说明
            "format_instructions": decision_parser.get_format_instructions(),
        }

        # 调用LLM
        # --------------- 原本的通用 JSON 解析（不校验字段/类型），保留备查 ---------------
        # chain = prompt | llm | JsonOutputParser()
        # result = chain.invoke(input_data)
        # --------------- 启用输出契约：用 DecisionOutput 做结构化校验 ---------------
        chain = prompt | llm | decision_parser
        result = chain.invoke(input_data)

        # 更新状态
        # model_dump() 把 Pydantic 对象转回普通 dict
        return {
            **state,
            "selected_plan": result.model_dump(),
            "current_phase": "report",
        }
    except Exception as e:
        return {
            **state,
            "error": f"决策阶段出错: {str(e)}",
            "current_phase": "decision",  # 保持在当前阶段
        }


# 第五阶段：报告 - 生成完整研究报告
def report_generation(state: ResearchAgentState) -> ResearchAgentState:
    """报告阶段：生成完整的投资研究报告"""

    print("5. 报告阶段：生成完整研究报告...")
    print(state)
    try:
        # 确保选定方案已存在
        if not state.get("selected_plan"):
            return {
                **state,
                "error": "报告阶段缺少选定方案",
                "current_phase": "decision",  # 回到决策阶段
            }

        # 准备提示
        prompt = ChatPromptTemplate.from_template(REPORT_PROMPT)

        # 构建输入
        input_data = {
            "research_topic": state["research_topic"],
            "industry_focus": state["industry_focus"],
            "time_horizon": state["time_horizon"],
            "perception_data": json.dumps(
                state["perception_data"], ensure_ascii=False, indent=2
            ),
            "world_model": json.dumps(
                state["world_model"], ensure_ascii=False, indent=2
            ),
            "selected_plan": json.dumps(
                state["selected_plan"], ensure_ascii=False, indent=2
            ),
        }

        # 调用LLM
        chain = prompt | llm | StrOutputParser()
        result = chain.invoke(input_data)

        # 更新状态
        return {**state, "final_report": result, "current_phase": "completed"}
    except Exception as e:
        return {
            **state,
            "error": f"报告生成阶段出错: {str(e)}",
            "current_phase": "report",  # 保持在当前阶段
        }


# 路由函数 - 根据当前阶段决定下一步
def router(state: ResearchAgentState) -> str:
    """根据当前阶段路由到下一步或结束"""

    # 如果有错误，保持在当前阶段
    if state.get("error"):
        return state["current_phase"]

    # 根据当前阶段决定下一步
    current = state["current_phase"]

    if current == "perception":
        return "modeling"
    elif current == "modeling":
        return "reasoning"
    elif current == "reasoning":
        return "decision"
    elif current == "decision":
        return "report"
    elif current == "report":
        return END
    else:
        return END


# 创建智能体工作流图
def create_research_agent_workflow() -> StateGraph:
    """创建深思熟虑型研究智能体工作流图"""

    # 创建状态流图，StateGraph是LangGraph中的一个类，用于创建状态图
    workflow = StateGraph(ResearchAgentState)

    # 添加节点
    workflow.add_node("perception", perception)  # 感知阶段
    workflow.add_node("modeling", modeling)  # 建模阶段
    workflow.add_node("reasoning", reasoning)  # 推理阶段
    workflow.add_node("decision", decision)  # 决策阶段
    workflow.add_node("report", report_generation)  # 报告阶段

    # 设置入口点
    workflow.set_entry_point("perception")  # 从感知阶段开始

    # 设置边，即状态之间的转换
    workflow.add_edge("perception", "modeling")  # 感知阶段到建模阶段
    workflow.add_edge("modeling", "reasoning")  # 建模阶段到推理阶段
    workflow.add_edge("reasoning", "decision")  # 推理阶段到决策阶段
    workflow.add_edge("decision", "report")  # 决策阶段到报告阶段
    workflow.add_edge(
        "report", END
    )  # 报告阶段到结束，END是LangGraph中的一个常量，表示结束

    # 编译工作流，将状态图转换为可执行的工作流，compile()方法返回一个可执行的工作流对象
    return workflow.compile()


# 运行研究智能体并返回结果
def run_research_agent(topic: str, industry: str, horizon: str) -> dict[str, Any]:
    """运行研究智能体并返回结果"""

    # 创建工作流对象，create_research_agent_workflow()方法返回一个可执行的工作流对象
    agent = create_research_agent_workflow()

    # 工作流的初始状态
    initial_state = {
        "research_topic": topic,
        "industry_focus": industry,
        "time_horizon": horizon,
        "perception_data": None,
        "world_model": None,
        "reasoning_plans": None,
        "selected_plan": None,
        "final_report": None,
        "current_phase": "perception",
        "error": None,
    }
    print("-------------------LangGraph Mermaid流程图绘制-------------------：")
    print(agent.get_graph().draw_mermaid())

    # 运行智能体，invoke()方法执行工作流，传入初始状态，返回最终状态
    result = agent.invoke(initial_state)

    return result  # 返回最终状态


# 主函数
if __name__ == "__main__":
    print("=== 深思熟虑智能体 - 智能投研助手 ===\n")
    print(f"使用模型：{MODEL_NAME}\n")

    # 用户输入
    topic = input("请输入研究主题 (例如: 新能源汽车行业投资机会): ")
    industry = input("请输入行业焦点 (例如: 电动汽车制造、电池技术): ")
    horizon = input("请输入时间范围 [短期/中期/长期]: ")

    print("\n智能投研助手开始工作...\n")

    try:
        # 运行智能体
        result = run_research_agent(topic, industry, horizon)

        # 处理结果
        if result.get("error"):
            print(f"\n发生错误: {result['error']}")
        else:
            print("\n=== 最终研究报告 ===\n")
            print(result.get("final_report", "未生成报告"))

            # 保存报告
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"research_report_{timestamp}.txt"

            with open(filename, "w", encoding="utf-8") as f:
                f.write(result.get("final_report", "未生成报告"))

            print(f"\n报告已保存为: {filename}")

    except Exception as e:
        print(f"\n运行过程中发生错误: {str(e)}")
