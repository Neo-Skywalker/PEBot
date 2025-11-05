import os
import shutil
import tempfile
import uuid
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

app = Flask(__name__)
CORS(app)  # 允许跨域

# 用户会话状态存储
session_data = {}
def print2file(*args, sep: str = ' ', end: str = '\n') -> None:
    line = sep.join(map(str, args)) + end
    # 终端输出
    print(line, end='')
    # 写入文件
    with open('./LLM_Buffer.txt', 'a', encoding='utf-8') as f:
        f.write(line)

from langchain_openai import ChatOpenAI
import os
from langchain_core.tools import tool
from math import sqrt
from math import pi
import re
from typing import TypedDict, Optional, Dict, Any, List, Union
from langgraph.graph import StateGraph, END
from langchain_core.runnables import Runnable
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate
from langchain.agents import create_tool_calling_agent, AgentExecutor
from pydantic import BaseModel
from sexpdata import loads, dumps, Symbol as SexpSymbol
import skip
from skip import Schematic
import chardet
import requests
from langchain_core.prompts import ChatPromptTemplate
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from langchain.callbacks.base import BaseCallbackHandler
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
import os
import pypandoc
import tiktoken
import tempfile
import time


class MouserSearchInput(BaseModel):
    keyword: str

# deepseek API
os.environ['OPENAI_API_KEY'] = 'sk-7c938c22e26c4265baf6a54a7361bd44'
os.environ['OPENAI_API_BASE'] = 'https://api.deepseek.com/v1'

llm = ChatOpenAI(
    model="deepseek-chat",
    temperature=0
)

# 定义需要调用的工具

# MOSFET计算

@tool
def calculate(power_kw: float, voltage_out_v: float, voltage_ac_rms_v: float) -> str:
    """
    计算MOSFET所需承受的电压与电流峰值。

    参数:
    - power_kw: 电路功率（单位：kW）
    - voltage_out_v: 电路输出电压（单位：V）
    - voltage_ac_rms_v: 输入交流电压的有效值（单位：V）

    返回:
    - voltage: MOSFET 需承受的最大电压峰值（单位：V）
    - current: MOSFET 需承受的最大电流峰值（单位：A）
    """
    current = power_kw * 1000 * sqrt(2) / voltage_ac_rms_v / 0.95
    voltage = voltage_out_v
    return f"{voltage:.2f}V, {current:.2f}A"


# 电容计算

@tool
def calculate_capacitance(power_kw: float, voltage_out_v: float) -> str:
    """
    计算电容器所需的最小容量（单位：法拉），用于滤波或储能场景。

    参数:
    - power_kw: 输出功率（单位：kW）
    - voltage_out_v: 输出电压（单位：V）

    返回:
    - capacitance: 电容器容量（单位：F）
    """
    power_w = power_kw * 1000
    delta_u = 0.05 * voltage_out_v  # 5%电压纹波
    capacitance = power_w / (2 * pi * 50 * delta_u * voltage_out_v) / 3
    return f"{capacitance:.6f}F"


# 比较大小

@tool
def compare_with_rating(actual: float, rated: float) -> bool:
    """
    比较实际值和额定值，返回是否在安全范围内。

    参数:
    - actual: 实际值（例如计算出的电流或电压）
    - rated: 器件额定值

    返回:
    - True 表示未超出额定值，False 表示超出
    """
    return actual <= rated

# 电感计算

@tool
def calculate_Inductance(voltage_out_v: float, power_kw: float, voltage_ac_rms_v: float) -> str:
    """
    计算电感所需的最小容量（单位：亨）。

    参数:
    - power_kw: 输出功率（单位：kW）
    - voltage_out_v: 输出电压（单位：V）
    - voltage_ac_rms_v: 输入交流电压的有效值（单位：V）

    返回:
    - inductance: 电容器容量（单位：H）
    """

    frequency = 300000 # 令开关频率为300kHz
    i_input = power_kw * 1000 / voltage_ac_rms_v
    delta_i = 0.05 * i_input  # 5%电流纹波
    inductance = voltage_out_v / 6 / frequency / delta_i
    return f"{inductance:.6f}H"

# 电流采样电阻计算

@tool
def calculate_resistance(power_kw: float, voltage_ac_rms_v: float) -> str:
    """
    计算电流采样电阻所需的最小数值（单位：欧姆）。

    参数:
    - power_kw: 输出功率（单位：kW）
    - voltage_ac_rms_v: 输入交流电压的有效值（单位：V）

    返回:
    - resistance: 电流采样电阻阻值（单位：Ω）
    """

    i_peak = sqrt(2) * power_kw * 1000 / voltage_ac_rms_v
    resistance = 0.003 / 0.0055 / i_peak
    return f"{resistance:.6f}ohm"

# 电压采样电阻计算

@tool
def calculate_v_resistance(voltage_out_v: float) -> str:
    """
    计算电压采样电阻所需的最小数值（单位：欧姆）。

    参数:
    - voltage_out_v: 输出电压（单位：V）

    返回:
    - resistance_v: 电压采样电阻阻值（单位：Ω）
    """

    R_top = 5100 * 4990 * voltage_out_v / 5200 / 2.5
    resistance_v = R_top / 3
    return f"{resistance_v:.6f}ohm"

# 保险丝计算

@tool
def calculate_fuse(power_kw: float, voltage_ac_rms_v: float) -> str:
    """
    计算保险丝所需的最小电压、电流容量。

    参数:
    - power_kw: 输出功率（单位：kW）
    - voltage_ac_rms_v: 输入交流电压的有效值（单位：V）

    返回:
    - voltage_fuse: 保险丝需具有的最小电压容量（单位：V）
    - current_fuse: 保险丝须具有的最小电流容量（单位：A）
    """

    current_fuse = power_kw * 1000 / voltage_ac_rms_v * 1.5
    voltage_fuse = voltage_ac_rms_v * sqrt(2) * 1.5
    return f"{voltage_fuse}V, {current_fuse:.6f}A"

# 浪涌电阻计算

@tool
def calculate_NTC_resistance(power_kw: float, voltage_ac_rms_v: float) -> str:
    """
    计算电压采样电阻所需的最小数值（单位：欧姆）。

    参数:
    - power_kw: 输出功率（单位：kW）
    - voltage_ac_rms_v: 输入交流电压的有效值（单位：V）

    返回:
    - resistance_NTC: 浪涌电阻阻值（单位：Ω）
    """
    i_rms = power_kw * 1000 / voltage_ac_rms_v
    i_rush = 8 * i_rms
    resistance_NTC = voltage_ac_rms_v * sqrt(2) / i_rush
    return f"{resistance_NTC:.6f}ohm"


# mouser搜索

@tool
def search_mouser_tool(input:str) -> Dict[str, Any]:
    """
    使用 Mouser API 根据关键词搜索元件。

    输入:
    - 搜索关键词，如 "600V 20A MOSFET" 或 "470uF capacitor" 或 "311uH inductor"，参数输入值应大于计算值，选择主流制造商生产的常见数值。

    输出:
    - 返回 Mouser API 的搜索结果字典（包含元件列表，型号、参数等信息）。
    """
    
    api_key = "2c304f00-7582-4e27-be01-00826b357473"
    url = "https://api.mouser.com/api/v1/search/keyword"
    headers = {"Content-Type": "application/json"}
    data = {
        "SearchByKeywordRequest": {
            "keyword": input,
            "records": 5,
            "partSearchOptions": "None"
        }
    }
    # print2file(input)
    response = requests.post(f"{url}?apiKey={api_key}", json=data, headers=headers, timeout=15, proxies={"http": None, "https": None})

    if response.status_code == 200:
        # print2file("成功调用mouser api搜索！")
        return response.json()
    else:
        return {"error": f"API调用失败，状态码: {response.status_code}", "response": response.text}
    
# 构建agent

# 工具
tools = [calculate, calculate_capacitance, compare_with_rating, calculate_Inductance]

# state中的变量
class AgentState(TypedDict):
    input: str
    if_input_valid: Optional[bool]
    iteration_count: int
    power_kw: Optional[Union[float, int]]
    voltage_out_v: Optional[Union[float, int]]
    voltage_ac_rms_v: Optional[Union[float, int]]
    voltage: Optional[float]
    current: Optional[float]
    capacitance: Optional[float]
    inductance: Optional[float]
    resistance:Optional[float]
    resistance_v:Optional[float]
    voltage_fuse: Optional[float]
    current_fuse: Optional[float]
    resistance_NTC: Optional[float]
    mosfet_model: Optional[str]
    capacitor_model: Optional[str]
    capacitor_capacitance_rating: Optional[float]
    capacitor_voltage_rating: Optional[float]
    mosfet_voltage_rating: Optional[float]
    mosfet_current_rating: Optional[float]
    lcsc_code: Optional[str]
    inductor_model: Optional[str]
    inductor_inductance_rating: Optional[float]
    resistance_model: Optional[str]
    resistance_rating: Optional[float]
    resistance_v_model: Optional[str]
    resistance_v_rating: Optional[float]
    fuse_model: Optional[str]
    fuse_voltage_rating: Optional[float]
    fuse_current_rating: Optional[float]
    ntc_model: Optional[str]
    ntc_resistance_rating: Optional[float]
    selection_reason: Optional[str]
    passed_check: Optional[bool]
    output: Optional[str]
    understand_input: Optional[float]
    understand_output: Optional[float]
    understand_time: Optional[float]
    search_input: Optional[float]
    search_output: Optional[float]
    search_time: Optional[float]
    pdf_input: Optional[float]
    pdf_output: Optional[float]
    pdf_time: Optional[float]

# 记录state中变量变化的装饰器定义
def track_state_diff(func):
    def wrapper(state: AgentState) -> AgentState:
        before = dict(state)
        result = func(state)
        after = dict(result)

        added_keys = [k for k in after if k not in before]
        removed_keys = [k for k in before if k not in after]
        changed_keys = [k for k in after if k in before and before[k] != after[k]]

        # print2file(f"\n[{func.__name__}] STATE DIFF")
        # if added_keys:
        #     print2file("  Added keys:", added_keys)
        # if removed_keys:
        #     print2file("  Removed keys:", removed_keys)
        # if changed_keys:
        #     print2file("  Changed keys:", changed_keys)
        return result
    return wrapper

@track_state_diff
def parse_input_with_llm(state: dict) -> dict:
    import time
    import traceback
    from typing import Optional

    # 定义数据结构
    class ParsedInput(BaseModel):
        power_kw: float | None
        voltage_out_v: float | None
        voltage_ac_rms_v: float | None

    # 构建 Prompt
    input_prompt = PromptTemplate.from_template("""
    你是电力电子工程师助手。请从以下用户需求中提取出以下参数（单位统一）：

    - power_kw: 电路的输出功率（单位：kW）
    - voltage_out_v: 输出电压（单位：V）
    - voltage_ac_rms_v: 输入电压（单位：V）

    仅以 JSON 形式输出这三项字段，不能多输出，格式如下：
    {{"power_kw": 3.3, "voltage_out_v": 400, "voltage_ac_rms_v": 200}}

    ⚠️ 注意：
    - 如果用户未提供某项信息、表达模糊或无法确定，请将对应字段填为 null。
    - 不要进行推测或补全。
    - 严格输出 JSON，无任何注释或解释。

    用户需求如下：
    {input}
    """)

    parser = JsonOutputParser(pydantic_object=ParsedInput)
    parse_chain: Runnable = input_prompt | llm | parser

    # 初始化监控字段
    state["if_input_valid"] = False
    state["understand_input"] = None
    state["understand_output"] = None
    state["understand_time"] = None

    try:
        start_time = time.time()
        # 调用 DeepSeek-Chat
        response = llm.invoke(input_prompt.format(input=state["input"]))
        # print2file(response)
        elapsed = round(time.time() - start_time, 3)

        # 从 DeepSeek 响应中获取 token 使用
        usage = getattr(response, "usage_metadata", {})  # 或者直接 response.usage_metadata
        # usage = getattr(response, "response_metadata", {}).get("token_usage", {})

        # usage = response.get("usage_metadata", {})
        state["understand_input"] = usage.get("input_tokens", 0)
        state["understand_output"] = usage.get("output_tokens", 0)

        # 解析结果
        parsed = parser.invoke(response)

        # 写入 state
        state["understand_time"] = elapsed

        print2file(f"✅ 提取结果: {parsed}")
        print2file(f"⏱️ 调用耗时: {elapsed:.2f}s | 输入token={state['understand_input']} | 输出token={state['understand_output']}")


    except Exception as e:
        state["parse_error"] = str(e)
        traceback.print_exc()
        return state

    # 字段有效性判断
    required_fields = ["power_kw", "voltage_out_v", "voltage_ac_rms_v"]
    valid = all(
        key in parsed and isinstance(parsed[key], (float, int)) and parsed[key] > 0
        for key in required_fields
    )

    if valid:
        state.update(parsed)
        state["if_input_valid"] = True

    return state


# 提取计算结果中的数值，计算结果格式为xxxV, xxxA; xxxF; xxxH
def extract_number(s: str) -> float:
    """从字符串中提取第一个数字（支持小数）"""
    match = re.search(r"[\d\.]+", s)
    if match:
        return float(match.group())
    else:
        raise ValueError(f"无法从字符串中提取数字：{s}")

def extract_voltage_and_current(s: str) -> dict:
    matches = re.findall(r"([\d\.]+)\s*[vVaA]", s)
    if len(matches) >= 2:
        return {
            "voltage": float(matches[0]),
            "current": float(matches[1]),
        }
    else:
        raise ValueError(f"无法从字符串中提取电压和电流：{s}")

# 第二个节点函数，根据输入参数计算选型参数
@track_state_diff
def calculate_params(state: dict) -> dict:
    # print2file("接收到的状态：", state)
    parsed = {
    "power_kw": state.get("power_kw"),
    "voltage_out_v": state.get("voltage_out_v"),
    "voltage_ac_rms_v": state.get("voltage_ac_rms_v"),
    }

    result_1 = calculate.invoke(parsed) # 计算MOSFET电压电流
    print2file("MOSFET需承受电压电流:", result_1)

    vc = extract_voltage_and_current(result_1)
    state.update(vc)

    result_2 = calculate_capacitance.invoke(parsed) # 计算电容容值
    print2file("所需电容容值:", result_2)

    state["capacitance"] = extract_number(result_2)

    result_3 = calculate_Inductance.invoke(parsed) # 计算电感感值
    print2file("所需电感感值:", result_3)


    state["inductance"] = extract_number(result_3)

    result_4 = calculate_resistance.invoke(parsed) # 计算采样电阻阻值
    state["resistance"] = extract_number(result_4)
    print2file("所需电流采样电阻阻值:", result_4)

    result_5 = calculate_v_resistance.invoke(parsed) # 计算电压采样电阻阻值
    state["resistance_v"] = extract_number(result_5)
    print2file("所需电压采样电阻阻值:", result_5) 
    result_6 = calculate_fuse.invoke(parsed) # 计算保险丝电压电流
    fuse = extract_voltage_and_current(result_6)
    state["voltage_fuse"] = fuse["voltage"]
    state["current_fuse"] = fuse["current"]
    print2file("保险丝需具有的最小电压容量和电流容量:", result_6)
    result_7 = calculate_NTC_resistance.invoke(parsed) # 计算浪涌电阻阻值
    state["resistance_NTC"] = extract_number(result_7)
    print2file("所需浪涌电阻阻值:", result_7)
    # add_subtitle("二、计算元件参数")
    # add_body(f"MOSFET 需承受的最大电压峰值: {vc['voltage']:.2f} V")
    # add_body(f"MOSFET 需承受的最大电流峰值: {vc['current']:.2f} A")
    # add_body(f"所需电容容值: {state['capacitance']:.6f} F")
    # add_body(f"所需电感感值: {state['inductance']:.6f} H")


    return state

# 提取llm输出的选型结果中的参数
def numtostr(val: float) -> str:
    """将数字转换为字符串，自动使用科学计数法或保留6位小数"""
    if abs(val) < 1e-3 or abs(val) > 1e3:
        return f"{val:.3e}"
    else:
        return f"{val:.6f}"

def extract_fields(response: str) -> Dict[str, Any]:
    result = {}

    # 统一处理：去除 Markdown 粗体 ** 和换行空格
    clean_response = re.sub(r'\*\*', '', response)
    clean_response = re.sub(r'\r', '', clean_response)

    mosfet_model = re.search(r"MOSFET型号[:：]?\s*([^\n\r]+)", clean_response, re.IGNORECASE)
    result["mosfet_model"] = mosfet_model.group(1).strip() if mosfet_model else None


    # 提取 MOSFET 额定电压
    mosfet_voltage = re.search(r"MOSFET额定电压[:：]?\s*([\d\.]+)\s*V", clean_response)
    result["mosfet_voltage_rating"] = float(mosfet_voltage.group(1)) if mosfet_voltage else None

    # 提取 MOSFET 额定电流
    mosfet_current = re.search(r"MOSFET额定电流[:：]?\s*([\d\.]+)\s*A", clean_response)
    result["mosfet_current_rating"] = float(mosfet_current.group(1)) if mosfet_current else None

    capacitor_model = re.search(r"电容型号[:：]?\s*([^\n\r]+)", clean_response)
    result["capacitor_model"] = capacitor_model.group(1).strip() if capacitor_model else None


    # 提取电容容值
    cap_cap = re.search(r"电容额定容值[:：]?\s*([\d\.]+)\s*(μF|uF|mF)?", clean_response, re.IGNORECASE)
    if cap_cap:
        val = float(cap_cap.group(1))
        unit = cap_cap.group(2)
        # print2file(unit)
        if unit:
            unit = unit.lower()
            if unit == 'mf':
                val *= 1e-3
            elif unit in ('μf', 'uf'):
                val *= 1e-6
        result["capacitor_capacitance_rating"] = val
    else:
        result["capacitor_capacitance_rating"] = None

    # print2file("电容容值:", result["capacitor_capacitance_rating"])

    # 电容额定电压
    cap_volt = re.search(r"电容.*额定电压[:：]?\s*([\d\.]+)\s*V", clean_response)
    result["capacitor_voltage_rating"] = float(cap_volt.group(1)) if cap_volt else None

    # LCSC 编码
    lcsc_code = re.search(r"LCSC编码[:：]?\s*([A-Za-z0-9-]+)", clean_response)

    result["lcsc_code"] = lcsc_code.group(1) if lcsc_code else None

    # print2file("lcsc_code:", type(result["lcsc_code"]))  # 确保 lcsc_code 是字符串
    # print2file("capacitor_capacitance_rating:", type(result["capacitor_capacitance_rating"]))  # 确保 mosfet_model 是字符串
    # 选型理由（提取“选型理由”开始到下一个标题或文末）
    selection_reason = re.search(r"选型理由[:：]?\s*([\s\S]+?)(?:\n#+|\Z)", clean_response)
    result["selection_reason"] = selection_reason.group(1).strip() if selection_reason else None

    inductor_model = re.search(r"电感型号[:：]?\s*([^\n\r]+)", clean_response)
    result["inductor_model"] = inductor_model.group(1).strip() if inductor_model else None

    # 提取电感感值
    ind_cap = re.search(r"电感额定感值[:：]?\s*([\d\.]+)\s*(μH|uH|mH)?", clean_response, re.IGNORECASE)
    if ind_cap:
        val = float(ind_cap.group(1))
        unit = ind_cap.group(2)
        # print2file(unit)
        if unit:
            unit = unit.lower()
            # print2file(unit)
            if unit == 'mh':
                val *= 1e-3
            elif unit in ('μh', 'uh'):
                val *= 1e-6
        result["inductor_inductance_rating"] = val
    else:
        result["inductor_inductance_rating"] = None

    # print2file(result["inductor_inductance_rating"])
    resistance_model = re.search(r"电流采样电阻型号[:：]?\s*([^\n\r]+)", clean_response)
    result["resistance_model"] = resistance_model.group(1).strip() if resistance_model else None

    resistance_cap = re.search(r"电流采样电阻阻值[:：]?\s*([\d\.]+)\s*(mΩ|mohm|ohm)?", clean_response, re.IGNORECASE)
    if resistance_cap:
        val = float(resistance_cap.group(1))
        unit = resistance_cap.group(2)
        if unit:
            unit = unit.lower()
            if unit in ('mω', 'mohm'):
                val *= 1e-3
        result["resistance_rating"] = val
    else:
        result["resistance_rating"] = None


    resistance_v_model = re.search(r"电压采样电阻型号[:：]?\s*([^\n\r]+)", clean_response)
    result["resistance_v_model"] = resistance_v_model.group(1).strip() if resistance_v_model else None
    resistance_v_cap = re.search(r"电压采样电阻阻值[:：]?\s*([\d\.]+)\s*(mΩ|mohm|ohm)?", clean_response, re.IGNORECASE)
    if resistance_v_cap:
        val = float(resistance_v_cap.group(1))
        unit = resistance_v_cap.group(2)
        if unit:
            unit = unit.lower()
            if unit in ('mω', 'mohm'):
                val *= 1e-3
        result["resistance_v_rating"] = val
    else:
        result["resistance_v_rating"] = None

    fuse_model = re.search(r"保险丝型号[:：]?\s*([^\n\r]+)", clean_response)
    result["fuse_model"] = fuse_model.group(1).strip() if fuse_model else None
    fuse_volt = re.search(r"保险丝.*额定电压[:：]?\s*([\d\.]+)\s*V", clean_response)
    result["fuse_voltage_rating"] = float(fuse_volt.group(1)) if fuse_volt else None
    fuse_curr = re.search(r"保险丝.*额定电流[:：]?\s*([\d\.]+)\s*A", clean_response)
    result["fuse_current_rating"] = float(fuse_curr.group(1)) if fuse_curr else None    
    ntc_model = re.search(r"浪涌电阻型号[:：]?\s*([^\n\r]+)", clean_response)
    result["ntc_model"] = ntc_model.group(1).strip() if ntc_model else None
    ntc_cap = re.search(r"浪涌电阻阻值[:：]?\s*([\d\.]+)\s*(mΩ|mohm|ohm)?", clean_response, re.IGNORECASE)
    if ntc_cap: 
        val = float(ntc_cap.group(1))
        unit = ntc_cap.group(2)
        if unit:
            unit = unit.lower()
            if unit in ('mω', 'mohm'):
                val *= 1e-3
        result["ntc_resistance_rating"] = val
    else:
        result["ntc_resistance_rating"] = None

    return result



# class UsageTrackingHandler(BaseCallbackHandler):
#     def __init__(self):
#         self.reset()

#     def reset(self):
#         self.llm_input_tokens = 0
#         self.llm_output_tokens = 0
#         self.llm_time = 0.0
#         self.tool_input_tokens = 0
#         self.tool_output_tokens = 0
#         self.tool_time = 0.0

#     def on_llm_start(self, serialized, prompts, **kwargs):
#         self._llm_start_time = time.time()

#     def on_llm_end(self, response, **kwargs):
#         self.llm_time += time.time() - self._llm_start_time
#         token_usage = getattr(response, "usage_metadata", None)
#         if token_usage:
#             self.llm_input_tokens += token_usage.get("input_tokens", 0)
#             self.llm_output_tokens += token_usage.get("output_tokens", 0)

#     def on_tool_start(self, serialized, input_str, **kwargs):
#         self._tool_start_time = time.time()

#     def on_tool_end(self, output, **kwargs):
#         self.tool_time += time.time() - self._tool_start_time
def count_tokens_deepseek(text) -> int:
    """对deepseek-chat估算token数，支持非字符串输入"""
    if text is None:
        return 0
    # 如果是dict或list，先转成字符串
    if not isinstance(text, str):
        import json
        try:
            text = json.dumps(text, ensure_ascii=False)
        except Exception:
            text = str(text)
    enc = tiktoken.get_encoding("cl100k_base")
    return len(enc.encode(text))
@track_state_diff
def select_devices(state: AgentState) -> AgentState:
    # 初始化或自增迭代计数器
    state["iteration_count"] = state.get("iteration_count") + 1
    print2file(f"第 {state['iteration_count']} 次选型尝试")

    # Prompt 模板
    prompt = ChatPromptTemplate.from_messages([
        ("system", 
         "你是一位专业的电力电子工程师，负责为 PFC 电路进行 BOM 选型。请根据以下参数，选择主流制造商生产的常见型号，设计搜索str格式的关键词，并调用工具 `search_mouser_tool` 搜索匹配的元件型号和参数：\n"
         "- MOSFET最小承受电压：{voltage} V\n"
         "- MOSFET最小承受电流电流：{current} A\n"
         "- 所需电容值：{capacitance} F\n"
         "- 所需电感值：{inductance} H\n"
         "- 所需电流采样电阻值：{resistance} ohm\n"
         "- 所需电压采样电阻值：{resistance_v} ohm\n"
         "- 保险丝最小承受电压：{voltage_fuse} V\n"
         "- 保险丝最小承受电流：{current_fuse} A\n"
         "- 所需浪涌电阻值：{resistance_NTC} ohm\n"
         "请根据 API 返回结果提取以下字段信息，如果搜索不到，请调整关键词重新搜索，或根据你掌握的电力电子知识合理选型，确保每一项都有合理结果。\n"
         "请务必严格按照以下格式输出，不得省略任一字段，请着重注意，任何一个不能输出为None：\n"
         "- MOSFET型号: xxx\n"
         "- MOSFET额定电压: xxx V\n"
         "- MOSFET额定电流: xxx A\n"
         "- 电容型号: xxx\n"
         "- 电容额定容值: xxx F\n"
         "- LCSC编码: xxx\n"
         "- 电感型号: xxx\n"
         "- 电感额定感值: xxx H\n"
         "- 电流采样电阻型号: xxx\n"
         "- 电流采样电阻阻值: xxx ohm\n"
         "- 电压采样电阻型号: xxx\n"
         "- 电压采样电阻阻值: xxx ohm\n"
         "- 保险丝型号: xxx\n"
         "- 保险丝额定电压: xxx V\n"
         "- 保险丝额定电流: xxx A\n"
         "- 浪涌电阻型号: xxx\n"
         "- 浪涌电阻阻值: xxx ohm\n"
         "- 选型理由: xxx\n"
         "注意：一旦你从工具中得到了合理结果，请立即停止调用工具，返回上述格式的完整答案。\n"
         "不要重复调用工具。\n\n"
        ),
        ("human", 
         "MOSFET最小承受电压：{voltage} V\nMOSFET最小承受电流：{current} A\n所需电容值：{capacitance} F\n所需电感值：{inductance} H\n所需电流采样电阻值：{resistance}\n所需电压采样电阻值：{resistance_v}\n保险丝最小承受电压：{voltage_fuse} V\n保险丝最小承受电流：{current_fuse} A\n所需浪涌电阻值：{resistance_NTC}\n\n"),
        ("placeholder", "{agent_scratchpad}")
    ])
    # 创建回调追踪器
    # usage_tracker = UsageTrackingHandler()

    # 构建 LLM Agent
    agent = create_tool_calling_agent(tools=[search_mouser_tool], prompt=prompt, llm=llm)
    # 构建 AgentExecutor，注册 callback
    executor = AgentExecutor(
    agent=agent,
    tools=[search_mouser_tool],
    verbose=True,
    # callbacks=[usage_tracker],
    )

    # executor = AgentExecutor(agent=agent, tools=[search_mouser_tool], verbose=True)

    # 记录开始时间
    start_time = time.time()

    # 调用 LLM
    response = executor.invoke({
        "input": state,
        "voltage": state["voltage"],
        "current": state["current"],
        "capacitance": state["capacitance"],
        "inductance": state["inductance"],
        "resistance": state["resistance"],
        "resistance_v": state["resistance_v"],
        "voltage_fuse": state["voltage_fuse"],
        "current_fuse": state["current_fuse"],
        "resistance_NTC": state["resistance_NTC"],
    })

    # 记录结束时间与统计信息
    end_time = time.time()
    duration = end_time - start_time

    # usage = response.get("usage", {})  # DeepSeek 会在 response 中返回 usage
    # # print2file(response)
    # input_tokens = usage.get("input_tokens", 0)
    # output_tokens = usage.get("output_tokens", 0)

    # 保存到 state 中
    # state["search_input"] = input_tokens
    # state["search_output"] = output_tokens
    # state["search_time"] = duration

    # # 统计 LLM 主调用
    # llm_token_usage = response.get("response_metadata", {}).get("token_usage", {})
    # print2file("LLM token usage:", llm_token_usage)
    # state["search_input"] = llm_token_usage.get("prompt_tokens", 0)
    # state["search_output"] = llm_token_usage.get("completion_tokens", 0)
    # state["search_time"] = response.get("additional_kwargs", {}).get("runtime", 0)

    # # 如果有工具调用
    # tools = response.get("additional_kwargs", {}).get("tool_calls", [])
    # state["tool_input_tokens"] = sum(
    #     t.get("response_metadata", {}).get("token_usage", {}).get("prompt_tokens", 0) 
    #     for t in tools
    # )
    # state["tool_output_tokens"] = sum(
    #     t.get("response_metadata", {}).get("token_usage", {}).get("completion_tokens", 0)
    #     for t in tools
    # )
    # state["tool_time"] = sum(
    #     t.get("runtime", 0)
    #     for t in tools
    # )
    # === 记录 LLM 与工具统计 ===
    input_text = response.get("input", "")
    output_text = response.get("output", "")
    input_tokens = count_tokens_deepseek(input_text)
    output_tokens = count_tokens_deepseek(output_text)
    state["search_input"] = input_tokens
    state["search_output"] = output_tokens
    state["search_time"] = round(duration, 3)

    # state["tool_input_tokens"] = usage_tracker.tool_input_tokens
    # state["tool_output_tokens"] = usage_tracker.tool_output_tokens
    # state["tool_time"] = round(usage_tracker.tool_time, 3)

    print2file(f"\n🔍 LLM输入token: {state['search_input']}, 输出token: {state['search_output']}, 耗时: {state['search_time']}s")
    # print2file(f"🔧 工具输入token: {state['tool_input_tokens']}, 输出token: {state['tool_output_tokens']}, 耗时: {state['tool_time']}s")
    # print2file(f"\n🔍 search_input: {state['search_input']} tokens")
    # print2file(f"🔍 search_output: {state['search_output']} tokens")
    # print2file(f"⏱️ search_time: {duration:.2f} s")

    # 提取字段
    print2file("\n📤 LLM 原始输出：\n", response["output"])
    extracted = extract_fields(response["output"])
    state.update(extracted)

    return state


# 第四个节点函数，比对llm的选型结果和计算结果，判断选型是否合理

@track_state_diff
def compare_ratings(state: AgentState) -> AgentState:
    # print2file("接收到的状态：",state)
    mosfet_voltage = state.get("mosfet_voltage_rating")
    mosfet_current = state.get("mosfet_current_rating")
    capacitor_capacitance = state.get("capacitor_capacitance_rating")
    inductor_inductance = state.get("inductor_inductance_rating")
    resistor_resistance = state.get("resistance_rating")
    resistor_v_resistance = state.get("resistance_v_rating")
    fuse_voltage = state.get("fuse_voltage_rating")
    fuse_current = state.get("fuse_current_rating")
    resistor_NTC = state.get("ntc_resistance_rating")
    # print2file("MOSFET 电压:", mosfet_voltage, "MOSFET 电流:", mosfet_current, "电容容值:", capacitor_capacitance)

    if mosfet_voltage is None:
        mosfet_voltage = 0.1
    if mosfet_current is None:
        mosfet_current = 0.1
    if capacitor_capacitance is None:
        capacitor_capacitance = 0.1
    if inductor_inductance is None:
        inductor_inductance = 0.1
    if resistor_resistance is None:
        resistor_resistance = 0.1
    if resistor_v_resistance is None:
        resistor_v_resistance = 0.1
    if fuse_voltage is None:
        fuse_voltage = 0.1
    if fuse_current is None:
        fuse_current = 0.1
    if resistor_NTC is None:
        resistor_NTC = 0.1

    voltage_check = compare_with_rating.invoke({
        "actual": state["voltage"],
        "rated": float(mosfet_voltage)
    })

    current_check = compare_with_rating.invoke({
        "actual": state["current"],
        "rated": float(mosfet_current)
    })

    cap_check = compare_with_rating.invoke({
        "actual": state["capacitance"],
        "rated": float(capacitor_capacitance)
    })

    inductor_check = compare_with_rating.invoke({
        "actual": state["inductance"],
        "rated": float(inductor_inductance)
    })
    resistor_check = compare_with_rating.invoke({
        "actual": state["resistance"],
        "rated": float(resistor_resistance)
    })
    resistor_v_check = compare_with_rating.invoke({
        "actual": state["resistance_v"],
        "rated": float(resistor_v_resistance)
    })

    fuse_v_check = compare_with_rating.invoke({
        "actual": state["voltage_fuse"],  
        "rated": float(fuse_voltage)
    })
    fuse_c_check = compare_with_rating.invoke({
        "actual": state["current_fuse"],
        "rated": float(fuse_current)
    })
    ntc_check = compare_with_rating.invoke({
        "actual": state["resistance_NTC"],
        "rated": float(resistor_NTC)
    })
    # print2file("电感检查结果：", inductor_check)

    state["voltage_check"] = voltage_check
    state["current_check"] = current_check
    state["capacitance_check"] = cap_check
    state["inductor_check"] = inductor_check
    state["resistor_check"] = resistor_check
    state["resistor_v_check"] = resistor_v_check
    state["fuse_v_check"] = fuse_v_check
    state["fuse_c_check"] = fuse_c_check
    state["ntc_check"] = ntc_check
    state["passed_check"] = voltage_check and current_check and cap_check and inductor_check and resistor_check and resistor_v_check and fuse_v_check and fuse_c_check and ntc_check
    # print2file("比较结果:", state["passed_check"])
    # add_subtitle("四、选型结果比对")
    # if state["passed_check"]:
    #     add_body("✅ 选型结果通过比对，所有器件均满足要求。")
    # else:
    #     add_body("❌ 选型结果未通过比对，存在不满足要求的器件，即将返回重新选型。")

    return state

# 第五个节点函数，整理输出内容
@track_state_diff
def final_output(state: AgentState) -> AgentState:
    if state["passed_check"]:
        # 从 state 中提取已有字段
        mosfet_model = state.get("mosfet_model")
        capacitor_model = state.get("capacitor_model")
        capacitance_rating = state.get("capacitor_capacitance_rating")
        lcsc_code = state.get("lcsc_code")
        inductor_model = state.get("inductor_model")
        inductor_inductance_rating = state.get("inductor_inductance_rating")
        resistance_model = state.get("resistance_model")
        resistance_rating = state.get("resistance_rating")
        resistance_v_model = state.get("resistance_v_model")
        resistance_v_rating = state.get("resistance_v_rating")
        fuse_model = state.get("fuse_model")
        fuse_voltage_rating = state.get("fuse_voltage_rating")
        fuse_current_rating = state.get("fuse_current_rating")
        ntc_model = state.get("ntc_model")
        ntc_resistance_rating = state.get("ntc_resistance_rating")

        # 构造最终输出
        state["output"] = (
            f"MOSFET型号: {mosfet_model}\n"
            f"电容型号: {capacitor_model}\n"
            f"容值: {capacitance_rating} F\n"
            f"LCSC编码: {lcsc_code}\n"
            f"电感型号: {inductor_model}\n"
            f"电感额定感值: {inductor_inductance_rating} H\n"
            f"电流采样电阻型号：{resistance_model}\n"
            f"电流采样电阻阻值：{resistance_rating} ohm\n"
            f"电压采样电阻型号：{resistance_v_model}\n"
            f"电压采样电阻阻值：{resistance_v_rating} ohm\n"
            f"保险丝型号：{fuse_model}\n"
            f"保险丝额定电压：{fuse_voltage_rating} V\n"
            f"保险丝额定电流：{fuse_current_rating} A\n"
            f"浪涌电阻型号：{ntc_model}\n"
            f"浪涌电阻阻值：{ntc_resistance_rating} ohm\n"
        )
        # add_subtitle("三、最终选型结果")
        # add_body(f"MOSFET型号: {mosfet_model}")
        # add_body(f"电容型号: {capacitor_model}")
        # add_body(f"容值: {capacitance_rating} F")
        # add_body(f"LCSC编码: {lcsc_code}")
        # add_body(f"电感型号: {inductor_model}")
        # add_body(f"电感额定感值: {inductor_inductance_rating} H")
    else:
        state["output"] = "当前选型未通过校验，请重新选择器件。"
    return state

# 第六个节点函数，生成选型报告并导出PDF
def sanitize_markdown(md_text: str) -> str:
    """
    修复 Markdown/LaTeX 中导致 Pandoc 或 LangChain 出错的语法：
    1. \text{...} -> \mathrm{...}
    2. { -> {{ , } -> }}  （避免被 PromptTemplate 误识别为变量）
    """
    import re
    # \text{xxx} → \mathrm{xxx}
    md_text = re.sub(r'\\text\{([^}]*)\}', r'\\mathrm{\1}', md_text)
    # 转义 { 和 }
    md_text = md_text.replace("{", "{{").replace("}", "}}")
    return md_text



# 假定 llm, ChatPromptTemplate, pypandoc 等在你的环境中已可用
# 并且此文件顶部已导入所需的包与装饰器
# from langchain_core.prompts.chat import ChatPromptTemplate
# import pypandoc

def escape_for_prompt(text: str) -> str:
    """
    将文本中的单花括号转为双花括号，用于安全地嵌入到 ChatPromptTemplate 的模板字符串中，
    避免 LangChain 在解析模板时把 {} 当作变量占位符解析。
    """
    if text is None:
        return ""
    return text.replace("{", "{{").replace("}", "}}")

def sanitize_for_pandoc(md: str) -> str:
    """
    预处理 LLM 生成的 Markdown，以减少 Pandoc/XeLaTeX 报错：
    - 将连着的双大括号 {{...}} -> {...}
    - 将 \text{...} -> \mathrm{...}（减少 pandoc 模板/latex 冲突）
    - 合并多余的大括号（将 {{X}} 或 {{{X}}} 简化为 {X}）
    - 将裸露的 \frac{...}{...} 包到 $...$ 中（如果没有 $ 包裹）
    - 将带下标的变量 a_{...} 包到 $...$ 中（如果没有 $ 包裹）
    注意：这一函数使用启发式正则，不能覆盖非常复杂或嵌套的 LaTeX 用法。
    """
    if md is None:
        return ""

    # # 1. 先把常见的双大括号还原为单大括号（避免上一次 escape/sanitize 导致的多余 brace）
    # md = md.replace("{{", "{").replace("}}", "}")

    # # 2. \text{...} -> \mathrm{...}
    # md = re.sub(r'\\text\{([^}]*)\}', r'\\mathrm{\1}', md)

    # # 3. 将像 \frac{{P}}{{V_{out} \cdot f}} 简化成 \frac{P}{V_{out} \cdot f}
    # md = re.sub(r'\\frac\{\s*\{([^}]+)\}\s*\}\s*\{\s*\{([^}]+)\}\s*\}', r'\\frac{\1}{\2}', md)

    # # 4. 合并多余的大括号（若出现 {{{...}}} -> {...}）
    # md = re.sub(r'\{+\s*([^{}]+?)\s*\}+', r'{\1}', md)

    # 5. 若出现裸露的 \frac{...}{...}（不在 $...$ 中），则包上一对 $，防止 LaTeX 在文本模式解释
    md = re.sub(r'(?<!\$)(\\frac\{[^}]+\}\{[^}]+\})(?!\$)', r'$\1$', md)

    # 6. 对类似 V_{out} 、 I_{in,peak} 这些下标项做同样处理（若不在 $...$ 中则包裹 $）
    #    注意避免处理代码块或已经包裹的数学，这里是启发式的处理
    md = re.sub(r'(?<!\$)([A-Za-z]+_\{[^}]+\})(?!\$)', r'$\1$', md)

    # 7. 若有连续两个美元符号（错误地生成了 $$...$$），保证其正确（这里不改动，只提示）
    return md

def make_cover_md(path: str, state: dict) -> None:
    """
    生成封面 + 大语言模型调用数据页（带封面背景）
    """
    import time

    title = "图腾柱PFC电路选型报告"
    date = time.strftime("%Y-%m-%d")

    # 从 state 读取三个阶段的调用统计
    def fmt(v):
        return f"{v:.2f}" if isinstance(v, (int, float)) else "—"

    understand_input = fmt(state.get("understand_input"))
    understand_output = fmt(state.get("understand_output"))
    understand_time = fmt(state.get("understand_time"))

    match_input = fmt(state.get("search_input"))
    match_output = fmt(state.get("search_output"))
    match_time = fmt(state.get("search_time"))

    report_input = fmt(state.get("pdf_input"))
    report_output = fmt(state.get("pdf_output"))
    report_time = fmt(state.get("pdf_time"))

    cover_md = rf"""
\AddCoverBackground
\begin{{titlepage}}
\centering

\vspace*{{4cm}}
{{\fontsize{{28}}{{34}}\selectfont \textbf{{{title}}} \par}}
\vspace{{10cm}}

{{\large \textbf{{参赛团队：清华大学电机工程与应用电子技术系}}\par}}
{{\large \textbf{{指导教师：孙凯}} \par}}
\vspace{{2cm}}
{{\textbf{{本报告及电路原理图由PEBOT Agent-v1.5模型生成}} \par}}

{{\normalsize {{生成日期:{date}}} \par}}
\end{{titlepage}}

% ====== 第二页：大语言模型调用数据 ======
\AddBodyBackground
\begin{{titlepage}}
\centering
\vspace*{{2cm}}
{{\fontsize{{20}}{{26}}\selectfont \textbf{{模型资源消耗统计}} \par}}
\vspace{{1cm}}

{{\normalsize 本项目依托清华大学电机工程与应用电子技术系 PEBOT 团队构建的智能 Agent，结合大语言模型的理解能力、专业电子元器件供应商接口及电力电子知识，理解用户自然语言输入并生成可下载的电路原理图文件。\\[6pt]
本次原理图设计及报告生成资源消耗情况如下：}}

\vspace{{1cm}}
\begin{{table}}[h!]
\centering
\renewcommand{{\arraystretch}}{{1.3}} % 调整行距
\setlength{{\tabcolsep}}{{10pt}} % 调整列间距
\begin{{tabular}}{{p{{5cm}}ccc}}
\toprule
\textbf{{阶段}} & \textbf{{输入 Tokens}} & \textbf{{输出 Tokens}} & \textbf{{耗时 / s}} \\
\midrule
输入需求理解阶段 & {understand_input} & {understand_output} & {understand_time} \\
智能选型匹配阶段 & {match_input} & {match_output} & {match_time} \\
生成选型报告阶段 & {report_input} & {report_output} & {report_time} \\
\bottomrule
\end{{tabular}}
\caption{{各阶段输入输出与耗时统计}}
\end{{table}}


\vfill
{{\small 本报告由AI生成，内容仅供参考。}}
\end{{titlepage}}

\ResetPageBackground
\AddBodyBackground
\newpage
"""

    with open(path, "w", encoding="utf-8") as f:
        f.write(cover_md)



def make_footer_md(path: str, state: dict) -> None:
    """
    生成声明页（LaTeX 格式）
    内容整体居中，排版规整
    """
    footer_md = r"""
\newpage
\ResetPageBackground
\AddFooterBackground
\begin{center}
{\Large \textbf{AI智能设计系统生成物声明}} \\[1cm]
\parbox{0.9\textwidth}{
\setlength{\parindent}{2em}
\noindent
本文件《图腾柱PFC电路选型报告》及其附属的电路原理图，
由清华大学电机工程与应用电子技术系PEBOT团队构建的智能电子设计自动化Agent自动生成。

为确保您准确理解本系统的能力与局限，特作如下声明：

\begin{enumerate}
  \item \textbf{系统构成与工作原理}

  系统包含三部分核心决策机制：大型语言模型、专业元器件API、人工设计规则库。
  模型负责理解需求与生成设计指令；API实时查询元器件信息；
  规则库由资深工程师维护，确保设计结果符合电气与DFM规范。

  \item \textbf{生成物的性质}

  系统输出的原理图为在当前输入参数与市场数据下生成的自动化结果，
  代表一种可行技术方案，而非唯一或最终方案。

  \item \textbf{关键限制与必要审核}

  自动生成的原理图是设计起点而非可直接用于生产的文件。
  在投入实际应用前，必须由合格工程师审核：
  \begin{itemize}
    \item 元器件选型与降额设计；
    \item 电路拓扑及稳定性；
    \item 信号、电源完整性与EMC；
    \item 与系统架构兼容性。
  \end{itemize}

  \item \textbf{责任界定}

  PEBOT团队 对系统稳定性与核心设计规则负责；
  用户对输入需求的准确性负责；
  对生成原理图进行最终审核与验证的责任由用户或其指定设计方承担。
\end{enumerate}

本系统旨在提高设计效率，而非替代工程师的专业判断。

\vspace{2cm}
\begin{flushright}
清华大学电机工程与应用电子技术系PEBOT团队
\end{flushright}
}
\end{center}
\ResetPageBackground
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(footer_md)


def make_header_tex(path: str) -> None:
    header = r"""
% ==========================================
%  PFC 报告 LaTeX Header（含三种背景模板）
% ==========================================
\usepackage[a4paper, top=2.5cm, bottom=5cm, left=2.5cm, right=2.5cm, headheight=25pt, headsep=20pt]{geometry}
\usepackage{fontspec}
\usepackage{xeCJK}
\setmainfont{Times New Roman}
\setCJKmainfont{SimSun}
\usepackage{setspace}
\usepackage{titlesec}
\usepackage{indentfirst}
\usepackage{graphicx}
\usepackage{eso-pic}
\usepackage{xcolor}
\usepackage{pagecolor}
\usepackage{booktabs}
\usepackage{array} 
\usepackage{fancyhdr}

% ---------- 页面与排版 ----------
\setlength{\parindent}{2em}
\onehalfspacing
\titleformat{\section}{\Large\bfseries}{\thesection}{1em}{}
\titleformat{\subsection}{\large\bfseries}{\thesubsection}{1em}{}
\titleformat{\subsubsection}{\normalsize\bfseries}{\thesubsubsection}{1em}{}

% ---------- 页眉设置 ----------
\setlength{\headheight}{35pt}   % ✅ 页眉高度（默认大约12pt，这里加倍）
\setlength{\headsep}{40pt}      % ✅ 页眉与正文间距（默认大约10pt）
\pagestyle{fancy}
\fancyhf{}                      % 清除默认页眉页脚
\fancyhead[R]{\fontsize{13pt}{15pt}\selectfont\textbf{图腾柱PFC电路选型报告}}  % ✅ 右上页眉
\renewcommand{\headrulewidth}{0.6pt}  % 页眉下横线
\renewcommand{\footrulewidth}{0pt}    % 无页脚横线

% ---------- 封面背景 ----------
\newcommand{\AddCoverBackground}{
  \AddToShipoutPictureBG*{
    \AtPageLowerLeft{
      \includegraphics[width=\paperwidth,height=\paperheight]{cover_bg.png}
    }
  }
}

% ---------- 正文背景 ----------
\newcommand{\AddBodyBackground}{
  \AddToShipoutPictureBG{
    \AtPageLowerLeft{
      \includegraphics[width=\paperwidth,height=\paperheight]{body_bg.png}
    }
  }
}

% ---------- 尾页背景 ----------
\newcommand{\AddFooterBackground}{
  \AddToShipoutPictureBG*{
    \AtPageLowerLeft{
      \includegraphics[width=\paperwidth,height=\paperheight]{footer_bg.png}
    }
  }
}

% ---------- 恢复纯白 ----------
\newcommand{\ResetPageBackground}{
  \ClearShipoutPictureBG
}

% ---------- 自动插入逻辑 ----------
% 封面 -> Reset -> AddBodyBackground
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(header)


# --------------------- 主要节点函数 ---------------------
import time

@track_state_diff
def generate_report(state: AgentState) -> AgentState:
    """
    生成报告主流程（集成 include-before/after/header 的方案2）
    """
    print2file("✍ 正在生成选型报告...")

    # PDF 输出文件
    output_file = "pfc_selection_report.pdf"
    max_retries = 5

    # ---------------------- 准备 prompt ----------------------
    base_prompt = ChatPromptTemplate.from_messages([
        ("system", 
         "你是一位专业的电力电子工程师，请基于用户输入和计算结果，生成一份完整的图腾柱PFC电路选型报告。"
         "报告结构必须包含：\n"
         "1. 图腾柱PFC电路简介\n"
         "2. 图腾柱PFC工程中，主功率电路、主控电路、辅助供电电路、驱动器电路、CW32主控电路、采样电路这六个模块的功能介绍\n"
         "3. 用户输入内容及分析（功率、电压、电流等参数）\n"
         "4. 参数计算原则（所有公式单独居中成行）\n"
         "5. 器件选型结果和对每个所选器件的介绍（注意适当换行）\n"
         "6. 选型说明\n"
         "7. 结论和对该工程原理图实际使用的建议\n\n"
         "请在此基础上丰富报告内容，增加可读性，不要罗列数据，不要列出报告生成日期\n"
         "请使用 Markdown 格式分级标题，并确保代码语法正确可编译，且条理清晰，内容专业。\n"
         "!!! 公式必须全部用$包裹，不能省略\n"),
        ("human", 
         "用户输入参数:\n"
         f"- 用户完整输入需求: {state.get('input','')}\n"
         f"- 功率: {state.get('power_kw','N/A')} kW\n"
         f"- 输出电压: {state.get('voltage_out_v','N/A')} V\n"
         f"- 输入电压: {state.get('voltage_ac_rms_v','N/A')} V\n\n"
         "计算结果:\n"
         f"- MOSFET承受电压: {state.get('voltage','N/A')}\n"
         f"- MOSFET承受电流: {state.get('current','N/A')}\n"
         f"- 电容容量: {state.get('capacitance','N/A')}\n"
         f"- 电感感值: {state.get('inductance','N/A')}\n"
         f"- 电流采样电阻阻值：{state.get('resistance','N/A')}\n"
         f"- 电压采样电阻阻值：{state.get('resistance_v','N/A')}\n"
         f"- 保险丝最小承受电压：{state.get('voltage_fuse','N/A')}\n"
         f"- 保险丝最小承受电流：{state.get('current_fuse','N/A')}\n"
         f"- 浪涌电阻阻值：{state.get('resistance_NTC','N/A')}\n\n"
         "最终选型:\n"
         f"- MOSFET型号: {state.get('mosfet_model','N/A')}\n"
         f"- 电容型号: {state.get('capacitor_model','N/A')}\n"
         f"- 电感型号: {state.get('inductor_model','N/A')}\n"
         f"- 电流采样电阻型号: {state.get('resistance_model','N/A')}\n"
         f"- 电压采样电阻型号: {state.get('resistance_v_model','N/A')}\n"
         f"- 保险丝型号: {state.get('fuse_model','N/A')}\n"
         f"- 浪涌电阻型号: {state.get('ntc_model','N/A')}\n\n"
        )
    ])

    # ---------------------- LLM 调用计时 ----------------------
    print2file("✍ 选型报告正文编辑中...")
    start_time = time.time()

    # 调用 LLM 生成报告内容
    response = llm.invoke(base_prompt.format_messages(input=state))
    # print2file(response)

    end_time = time.time()
    duration = end_time - start_time

    pdf_usage = response.response_metadata.get("token_usage", {})
    state["pdf_input"] = pdf_usage.get("prompt_tokens", 0)
    state["pdf_output"] = pdf_usage.get("completion_tokens", 0)
    state["pdf_time"] = duration

    print2file(f"⏱️ PDF生成耗时: {duration:.2f}s | 输入token={state['pdf_input']} | 输出token={state['pdf_output']}")

    # 保存 Markdown 报告内容
    markdown_report_raw = response.content or ""
    state["report_markdown"] = markdown_report_raw
    print2file("✅ 选型报告正文已生成！")

    # ---------------------- 准备临时文件 ----------------------
    tmpdir = tempfile.mkdtemp(prefix="pfc_report_")
    cover_path = os.path.join(tmpdir, "cover.md")
    footer_path = os.path.join(tmpdir, "footer.md")
    header_path = os.path.join(tmpdir, "header.tex")

    make_cover_md(cover_path, state)
    make_footer_md(footer_path, state)
    make_header_tex(header_path)

    # ---------------------- Pandoc 转 PDF ----------------------
    for attempt in range(1, max_retries + 1):
        print2file(f"➡️ pdf生成尝试 {attempt}/{max_retries} ...")
        pandoc_ready = markdown_report_raw

        try:
            extra_args = [
                "--standalone",
                "--pdf-engine=xelatex",
                "-V", "mainfont=Times New Roman",
                "-V", "CJKmainfont=SimSun",
                "-V", "fontsize=12pt",
                # "-V", "geometry:margin=2cm",
                f"--include-before-body={cover_path}",
                f"--include-after-body={footer_path}",
                f"--include-in-header={header_path}"
            ]

            pypandoc.convert_text(
                pandoc_ready,
                "pdf",
                format="md",
                outputfile=output_file,
                extra_args=extra_args
            )

            print2file(f"✅ 选型报告已生成: {output_file}")
            state["pdf_path"] = output_file
            return state

        except Exception as e:
            print2file(f"⚠️ Pandoc 第 {attempt} 次失败: {e}")
            if attempt == max_retries:
                print2file("❌ 已达到最大重试次数，报告生成失败。")
                state["pdf_path"] = None
                return state

            print2file("🛠️ 选型报告正文修改中...")
            escaped_md = escape_for_prompt(markdown_report_raw)
            escaped_err = escape_for_prompt(str(e))

            fix_prompt = ChatPromptTemplate.from_messages([
                ("system", f"""
                            你是一位熟悉 Pandoc + XeLaTeX 的 Markdown 校正专家。\n
                            请仔细检查以下 Markdown 文本的数学环境（$ 和 $$）。\n
                            **要求：**\n
                            1. 所有公式必须合法且可在 LaTeX 中编译；\n
                            2. 不允许在 `$$ ... $$` 中再出现 `$`；\n
                            3. 如果原本是行间公式，请用 `$$ ... $$` 包裹；\n
                            4. 如果是行内公式，请用单 `$...$`；\n
                            5. 不改变正文内容与结构；\n
                            6. 保留中文及符号的正确显示。\n
                        """),
                ("human", f"Pandoc 报错信息：\n{escaped_err}\n\n"
                          f"需要修改的 Markdown 内容：\n\n{escaped_md}")
            ])

            fix_response = llm.invoke(fix_prompt.format_messages())
            print2file(fix_prompt.format_messages())
            markdown_report_raw = fix_response.content or ""
            state["report_markdown"] = markdown_report_raw
            print2file("✅ 选型报告正文已修正！")

    # 若循环结束（理论上不会到这里）
    return state


# 最后一个节点函数，用户输入无效的情况
@track_state_diff
def input_invalid(state: AgentState) -> AgentState:
    return state

# 定义条件，选型比对通过则整理输出，不通过则回去重新选型；迭代次数超过十次也强制输出
def condition(state):
    # 如果检查通过，直接输出结果
    if state["passed_check"]:
        return "final_output"
    # 如果检查未通过，但迭代次数 >= 10，也强行输出
    elif state.get("iteration_count", 0) >= 1:
        return "final_output"
    # 否则继续回到选型阶段
    else:
        return "select_devices"
    
# 定义条件，用户有效则继续计算参数，无效则进入最后节点
def check_input_validity(state):
    return "calculate_params" if state.get("if_input_valid", False) else "input_invalid"


# 节点和边定义
workflow = StateGraph(AgentState)

workflow.add_node("parse_input", parse_input_with_llm) 
workflow.add_node("input_invalid", input_invalid)

workflow.add_node("calculate_params", calculate_params)
workflow.add_node("select_devices", select_devices)
workflow.add_node("compare_ratings", compare_ratings)
workflow.add_node("final_output", final_output)
workflow.add_node("generate_report", generate_report)

workflow.set_entry_point("parse_input")
workflow.add_edge("calculate_params", "select_devices")
workflow.add_edge("select_devices", "compare_ratings")

workflow.add_conditional_edges(
    "parse_input",
    check_input_validity,
    {
        "calculate_params": "calculate_params",
        "input_invalid": "input_invalid",
    }
)
workflow.add_conditional_edges(
    "compare_ratings",
    condition,
    {
        "final_output": "final_output",
        "select_devices": "select_devices",
    }
)

workflow.add_edge("final_output", "generate_report")
workflow.add_edge("generate_report", END)
workflow.add_edge("input_invalid", END)

# 编译生成图
graph = workflow.compile()



# 输出原理图

# 定义写进kicad元件库中的格式
def format_sexp(sexp, indent=0):
    """格式化 sexp，为 KiCad 输出做美观缩进"""
    INDENT = "  "
    if isinstance(sexp, list):
        if not sexp:
            return "()"
        first = format_atom(sexp[0])
        if len(sexp) == 1:
            return f"({first})"
        items = [format_sexp(item, indent + 1) for item in sexp[1:]]
        joined = "\n".join(f"{INDENT * (indent + 1)}{line}" for line in items)
        return f"({first}\n{joined}\n{INDENT * indent})"
    else:
        return format_atom(sexp)

def format_atom(atom):
    if isinstance(atom, SexpSymbol):
        return atom.value()
    elif isinstance(atom, str):
        return f"\"{atom}\""  # 总是加引号以符合 KiCad 要求
    else:
        return str(atom)

# 定义将修改的元件写入元件库的函数
def update_symbol_and_lib_id_in_sym_file(sym_path, old_name, new_name, out_path=None):
    if out_path is None:
        out_path = sym_path

    with open(sym_path, 'r', encoding='utf-8') as f:
        content = f.read()

    sexp = loads(f"({content})")

    if not (isinstance(sexp, list) and len(sexp) > 0 and isinstance(sexp[0], list) and sexp[0][0] == SexpSymbol("kicad_symbol_lib")):
        print2file("❌ 错误：不是有效的 kicad_symbol_lib 文件结构。")
        return

    lib_content = sexp[0]  # kicad_symbol_lib 的内容列表

    header_items = []
    modified_symbols = []

    
    def rename_symbol_in_subtree(symbol_item, old_name, new_name):
        """递归修改符号和子符号的名字"""
        
        # 修改顶层符号
        symbol_name = str(symbol_item[1])
        if old_name in symbol_name:
            # print2file(f"🔍 当前符号结构: {symbol_item}")
            print2file(f"✅ 找到符号: {symbol_name}，修改为: {new_name}")
            symbol_item[1] = f"{new_name}"

        # 修改子符号（如果有的话）
        for sub_item in symbol_item[2:]:  # 如果有子符号，就遍历它们
            if isinstance(sub_item, list) and sub_item[0] == SexpSymbol("symbol"):
                # print2file(f"🔍 当前子项: {sub_item}")
                rename_symbol_in_subtree(sub_item, old_name, f"{new_name}_1_0")

            if isinstance(sub_item, list) and sub_item[0] == SexpSymbol("property"):
                # print2file("找到property!")
                # 查找并修改 description
                if len(sub_item) > 2 and str(sub_item[1]) == "Description":
                    # print2file(f"✅ 找到 description 属性，修改为: {new_name}")
                    sub_item[2] = new_name  # 修改 description 的值
                # else:
                #     print2file("未找到description属性❌")
            # else:
            #     print2file("未找到property!")
                    
    # 遍历库内容，处理顶层符号和子符号
    for item in lib_content[1:]:  # 跳过 kicad_symbol_lib
        if isinstance(item, list) and item[0] == SexpSymbol("symbol"):
            rename_symbol_in_subtree(item, old_name, new_name)
            modified_symbols.append(item)
        else:
            header_items.append(item)

    if not modified_symbols:
        print2file("⚠️ 没找到任何包含匹配的 symbol。")
        return

    # 构造新的 sexp 树结构
    new_sexp = [SexpSymbol("kicad_symbol_lib")] + header_items + modified_symbols

    # 写入格式化内容
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(format_sexp(new_sexp))

    print2file(f"✅ 已写入包含修改内容的文件：{out_path}")


# 找到元件库中需要被修改的内容
def find_lib_symbols_section(sch_data):
    for item in sch_data:
        if isinstance(item, list) and item and item[0] == SexpSymbol('lib_symbols'):
            print2file(f"找到(lib_symbols) section")
            return item
    raise ValueError('未找到 (lib_symbols) section')

# 判断元件库中是否已有指定元件
def is_symbol_in_lib(lib_symbols, lib_symbol_name):
    for item in lib_symbols[1:]:
        # print2file(item[1])
        if isinstance(item, list) and item[0] == SexpSymbol('symbol'):
            if item[1] == lib_symbol_name:
                return True
    return False

# 提取出元件库中的元件信息
def extract_symbol_from_library(library_data, symbol_name):
    for item in library_data:
        if isinstance(item, list) and item and item[0] == SexpSymbol('symbol'):
            if item[1] == symbol_name:
                # print2file(f"找到符号: {item[1]}")
                return item
    raise ValueError(f'符号 {symbol_name} 未在库中找到！')

# 修改元件名
def modify_symbol_name_in_list(symbol_list, lib_name):
    if symbol_list and symbol_list[0] == SexpSymbol('symbol'):
        old_name = symbol_list[1]
        symbol_list[1] = f'{lib_name}:{old_name}'
        print2file(f"已将符号名从 {old_name} 改为 {symbol_list[1]}")
    else:
        raise ValueError('这个不是一个(symbol ...)结构，不能直接改名字')

# 在原理图中插入修改后的元件
def insert_symbol_if_missing(sch_data, library_data, symbol_name, lib_name):
    lib_symbols = find_lib_symbols_section(sch_data)
    full_lib_symbol_name = f"{lib_name}:{symbol_name}"

    if is_symbol_in_lib(lib_symbols, full_lib_symbol_name):
        print2file(f"符号 {full_lib_symbol_name} 已经存在，跳过！")
        return

    # 提取库里的symbol
    symbol_data = extract_symbol_from_library(library_data, symbol_name)
    modify_symbol_name_in_list(symbol_data, lib_name)
    print2file(f"从元件库中提取 {symbol_name} 符号信息.")
    # print2file(f"Symbol data: {symbol_data}")

    lib_symbols.append(symbol_data)
    print2file(f"将 {full_lib_symbol_name} 插入原理图")
    if is_symbol_in_lib(lib_symbols, full_lib_symbol_name):
        print2file(f"符号 {full_lib_symbol_name} 已经存在，跳过！")


# 更新元件信息
def update_lib_id_in_raw(symbol, new_lib_id):
    found = False
    for item in symbol.raw:
        if isinstance(item, list) and len(item) == 2:
            if item[0] == SexpSymbol("lib_id"):
                print2file(f"🛠 正在更新 lib_id：{item[1]} -> {new_lib_id}")
                item[1] = new_lib_id
                symbol.lib_id = new_lib_id  # 更新 skip 的缓存
                found = True
                break

    if not found:
        # 如果没有找到 lib_id，需要新加一个
        print2file(f"⚠️ 没找到 lib_id，自动添加：{new_lib_id}")
        lib_id_item = [SexpSymbol("lib_id"), new_lib_id]
        symbol.raw.insert(0, lib_id_item)  # 一般放在最前面
        symbol.lib_id = new_lib_id  # 更新 skip 的缓存



# 文件格式转换
def convert_gbk_to_utf8(src_path, dst_path):
    with open(src_path, 'r', encoding='gbk') as f:
        content = f.read()
    with open(dst_path, 'w', encoding='utf-8') as f:
        f.write(content)

# 遍历子页中的所有器件
def set_or_add_property(symbol, name, value):
    # 遍历已有属性并修改值
    for prop in symbol.property:
        if prop.name == name:
            prop.value = value
            print2file(f"属性 {name} 已更新为 {value}")
            return
    # 如果不存在该字段，添加新的属性
    symbol.property.append(skip.Property(name, value))
    print2file(f"属性 {name} 已添加并设置为 {value}")


# 前端后端交互

def f1(user_prompt: str, file_location: str, pdf_location: str) -> List[str]:

    """
    Input :
        user_input:用户关于所选电路的功率参数的说明
        file_location: pfc.kicad_sch所在的文件路径
    Output:
        List[0]: LLM输出的自然语言回答，例如“好的，我已经帮您完成器件选型和替换”
        List[1]: MOSFET选型结果
        List[2]: 电容选型结果
        List[3]: 电感选型结果
        List[4]: 电流采样电阻选型结果
        List[5]: 电压采样电阻选型结果
        List[6]: 保险丝选型结果
        List[7]: 浪涌电阻选型结果
        List[8]: 被修改后的新文件所在的文件路径
        List[9]: 生成选型报告所在路径
    """

    #其他要求:具备一定的鲁棒性，如果用户输入的是不相关的文字，函数应当能在List[0]中告知用户输入
    #不相关，此时List[4]固定为None。

    result = ["", "", "", "", "", "", "", "", None, None]  # 初始化结果列表
    # add_title("PFC 电路设计报告")
    initial_state = {"input": user_prompt, "iteration_count": 0}
    final_state = graph.invoke(initial_state)
    print2file("最终状态:", final_state)
    pdf_output_path = pdf_location
    
    # === 生成PDF ===
    # doc = SimpleDocTemplate(pdf_output_path)
    # story = []
    # ✅ 检查输入是否有效
    if not final_state.get("if_input_valid", False):
        result[0]= "⚠️ 抱歉，无法识别您的输入或您的输入不完整，请提供明确的电路参数（包含功率等级、输入电压输出电压）。"
        result[1:8] = [None] * 7
        # add_subtitle("输入检查结果:")
        # add_body("⚠️ 抱歉，无法识别您的输入或您的输入不完整，请提供明确的电路参数（包含功率等级、输入电压输出电压）。")
        # save_pdf(pdf_output_path)
        result[9] = pdf_output_path
        return result

    selected_mosfet = final_state["mosfet_model"]
    selected_capacitor = final_state["capacitor_model"]
    c_value = final_state["capacitor_capacitance_rating"]
    c_LCSC = final_state["lcsc_code"]
    selected_inductor = final_state["inductor_model"]
    l_value = final_state["inductor_inductance_rating"]
    selected_resistor = final_state["resistance_model"]
    r_value = final_state["resistance_rating"]
    selected_resistor_v = final_state["resistance_v_model"]
    r_v_value = final_state["resistance_v_rating"]
    selected_fuse = final_state["fuse_model"]
    fuse_v_value = final_state["fuse_voltage_rating"]
    fuse_c_value = final_state["fuse_current_rating"]
    selected_ntc = final_state["ntc_model"]
    ntc_value = final_state["ntc_resistance_rating"]
    

    print2file(f"选型结果")
    print2file(selected_mosfet)
    print2file(selected_inductor)
    print2file(selected_capacitor)
    print2file(c_value)
    print2file(c_LCSC)
    print2file(l_value)
    print2file(selected_resistor)
    print2file(r_value)
    print2file(selected_resistor_v)
    print2file(r_v_value)
    print2file(selected_fuse)
    print2file(selected_ntc)
    print2file(ntc_value)


    result[0] = final_state["selection_reason"]
    result[1] = final_state["mosfet_model"]
    result[2] = final_state["capacitor_model"]
    result[3] = final_state["inductor_model"]
    result[4] = final_state["resistance_model"]
    result[5] = final_state["resistance_v_model"]
    result[6] = final_state["fuse_model"]
    result[7] = final_state["ntc_model"]
    # add_subtitle("四、选型说明")
    # add_body(result[0])
    # save_pdf(pdf_output_path)
    result[9] = pdf_output_path

    old_symbol_name = "C3M0021120K"
    new_symbol_name = f"{selected_mosfet}"

    old_symbol_name_C = "ST-50470UF450V01EC4326"
    new_symbol_name_C = f"{selected_capacitor}"

    old_symbol_name_l = "PQ59电感"
    new_symbol_name_l = f"{selected_inductor}"

    old_symbol_name_r = "PA2512FKF7T0R02E"
    new_symbol_name_r = f"{selected_resistor}"

    old_symbol_name_r_v = "电阻"
    new_symbol_name_r_v = f"{selected_resistor_v}"

    
    old_symbol_name_fuse = "0463020.ER"
    new_symbol_name_fuse = f"{selected_fuse}"

    old_symbol_name_ntc = "10Ω ±20%_C122778"
    new_symbol_name_ntc = f"{selected_ntc}"

    update_symbol_and_lib_id_in_sym_file(
        sym_path="ProDoc_Sch-easyedapro.kicad_sym",
        old_name=old_symbol_name,
        new_name=new_symbol_name,
        out_path="ProDoc_Sch-easyedapro_modified.kicad_sym"
    )

    update_symbol_and_lib_id_in_sym_file(
        sym_path="ProDoc_Sch-easyedapro_modified.kicad_sym",
        old_name=old_symbol_name_C,
        new_name=new_symbol_name_C,
        out_path="ProDoc_Sch-easyedapro_modified.kicad_sym"
    )

    update_symbol_and_lib_id_in_sym_file(
        sym_path="ProDoc_Sch-easyedapro_modified.kicad_sym",
        old_name=old_symbol_name_l,
        new_name=new_symbol_name_l,
        out_path="ProDoc_Sch-easyedapro_modified.kicad_sym"
    )

    update_symbol_and_lib_id_in_sym_file(
        sym_path="ProDoc_Sch-easyedapro_modified.kicad_sym",
        old_name=old_symbol_name_r,
        new_name=new_symbol_name_r,
        out_path="ProDoc_Sch-easyedapro_modified.kicad_sym"
    )


    update_symbol_and_lib_id_in_sym_file(
        sym_path="ProDoc_Sch-easyedapro_modified.kicad_sym",
        old_name=old_symbol_name_r_v,
        new_name=new_symbol_name_r_v,
        out_path="ProDoc_Sch-easyedapro_modified.kicad_sym"
    )

    update_symbol_and_lib_id_in_sym_file(
        sym_path="ProDoc_Sch-easyedapro_modified.kicad_sym",
        old_name=old_symbol_name_fuse,
        new_name=new_symbol_name_fuse,
        out_path="ProDoc_Sch-easyedapro_modified.kicad_sym"
    )

    update_symbol_and_lib_id_in_sym_file(
        sym_path="ProDoc_Sch-easyedapro_modified.kicad_sym",
        old_name=old_symbol_name_ntc,
        new_name=new_symbol_name_ntc,
        out_path="ProDoc_Sch-easyedapro_modified.kicad_sym"
    )


    # 加载主 schematic 文件
    sch = Schematic(file_location)
    print2file("文件加载成功！")

    with open('ProDoc_Sch-easyedapro_modified.kicad_sym', 'r', encoding='utf-8') as f:
        lib_text = f.read()

    # 解析
    lib_data = loads(lib_text)

    # 遍历器件，找到特定的器件
    for symbol in sch.symbol:
        val = ref = None
        for prop in symbol.property:
            if prop.name == 'Value':
                val = prop.value
            if prop.name == 'Reference':
                ref = prop.value
            if prop.name == 'Manufacturer_Part':
                part = prop.value

        # 找到指定器件
        if val == "C3M0021120K":
            print2file(f"\n✅ 找到器件: Value={val}, Reference={ref}")
            update_lib_id_in_raw(symbol, f"ProDoc_Sch-easyedapro_modified.kicad_sym:{selected_mosfet}")
            set_or_add_property(symbol, "Value", selected_mosfet)
            set_or_add_property(symbol, "Manufacturer_Part", selected_mosfet)
            set_or_add_property(symbol, "LCSC_Part_Name", selected_mosfet)
            print2file("🔍 所有属性：")
            for p in symbol.property:
                print2file(f"{p.name} = {p.value}")
            # print2file(f"{symbol.lib_id}")
            # print2file(symbol.s_expr)

        if ref == "C14" or ref == "C15" or ref == "C16":
            print2file(f"\n✅ 找到器件: Value={val}, Reference={ref}")
            update_lib_id_in_raw(symbol, f"ProDoc_Sch-easyedapro_modified.kicad_sym:{selected_capacitor}")
            set_or_add_property(symbol, "Value", f"{c_value}F")
            set_or_add_property(symbol, "Manufacturer_Part", selected_capacitor)
            set_or_add_property(symbol, "LCSC_Part_Name", c_LCSC)
            set_or_add_property(symbol, "Description", f"{selected_capacitor},{c_value}F")
            print2file("🔍 所有属性：")
            for p in symbol.property:
                print2file(f"{p.name} = {p.value}")
            # print2file(f"{symbol.lib_id}")
            # print2file(symbol.s_expr)

        if ref == "L4":
            print2file(f"\n✅ 找到器件: Value={val}, Reference={ref}")
            update_lib_id_in_raw(symbol, f"ProDoc_Sch-easyedapro_modified.kicad_sym:{selected_inductor}")
            set_or_add_property(symbol, "Value", f"{l_value}H")
            print2file("🔍 所有属性：")
            for p in symbol.property:
                print2file(f"{p.name} = {p.value}")
            # print2file(f"{symbol.lib_id}")
            # print2file(symbol.s_expr)
        
        if ref == "R7" or ref == "R8" or ref == "R9":
            print2file(f"\n✅ 找到器件: Value={val}, Reference={ref}")
            update_lib_id_in_raw(symbol, f"ProDoc_Sch-easyedapro_modified.kicad_sym:{selected_resistor}")
            set_or_add_property(symbol, "Value", f"{r_value}Ω")
            set_or_add_property(symbol, "Manufacturer_Part", selected_resistor)
            print2file("🔍 所有属性：")
            for p in symbol.property:
                print2file(f"{p.name} = {p.value}")
            # print2file(f"{symbol.lib_id}")
            # print2file(symbol.s_expr)

        if ref == "R88" or ref == "R89" or ref == "R90" or ref == "R91" or ref == "R95" or ref == "R96":
            print2file(f"\n✅ 找到器件: Value={val}, Reference={ref}")
            update_lib_id_in_raw(symbol, f"ProDoc_Sch-easyedapro_modified.kicad_sym:{selected_resistor_v}")
            set_or_add_property(symbol, "Value", f"{r_v_value}Ω")
            set_or_add_property(symbol, "Manufacturer_Part", selected_resistor_v)
            print2file("🔍 所有属性：")
            for p in symbol.property:
                print2file(f"{p.name} = {p.value}")
            # print2file(f"{symbol.lib_id}")
            # print2file(symbol.s_expr)

        if ref == "F1":
            print2file(f"\n✅ 找到器件: Value={val}, Reference={ref}")
            update_lib_id_in_raw(symbol, f"ProDoc_Sch-easyedapro_modified.kicad_sym:{selected_fuse}")
            set_or_add_property(symbol, "Description", f"电压等级{fuse_v_value}V, 电流等级{fuse_c_value}A")
            set_or_add_property(symbol, "Value", f"{selected_fuse}")
            set_or_add_property(symbol, "Manufacturer_Part", selected_fuse)
            print2file("🔍 所有属性：")
            for p in symbol.property:
                print2file(f"{p.name} = {p.value}")
            # print2file(f"{symbol.lib_id}")
            # print2file(symbol.s_expr)
        
        if ref == "R11" or ref == "R13":
            print2file(f"\n✅ 找到器件: Value={val}, Reference={ref}")
            update_lib_id_in_raw(symbol, f"ProDoc_Sch-easyedapro_modified.kicad_sym:{selected_ntc}")
            set_or_add_property(symbol, "Description", f"{ntc_value}Ω")
            set_or_add_property(symbol, "Value", f"{selected_ntc}")
            set_or_add_property(symbol, "Manufacturer_Part", selected_ntc)
            print2file("🔍 所有属性：")
            for p in symbol.property:
                print2file(f"{p.name} = {p.value}")
            # print2file(f"{symbol.lib_id}")
            # print2file(symbol.s_expr)
    # 保存修改后的子原理图
    sch.write("output_proj.kicad_sch")


    # Detect the encoding of the file
    with open('output_proj.kicad_sch', 'rb') as f:
        raw_data = f.read()
        detected_encoding = chardet.detect(raw_data)['encoding']

    # Read the file using the detected encoding
    with open('output_proj.kicad_sch', 'r', encoding=detected_encoding) as f:
        sch_text = f.read()
        # 解析
    sch_data = loads(sch_text)

        # 连续插入需要的元件
    insert_symbol_if_missing(
        sch_data,
        lib_data,
        symbol_name=f'{selected_mosfet}', 
        lib_name='ProDoc_Sch-easyedapro_modified.kicad_sym'
    )

    insert_symbol_if_missing(
        sch_data,
        lib_data,
        symbol_name=f'{selected_capacitor}', 
        lib_name='ProDoc_Sch-easyedapro_modified.kicad_sym'
    )

    insert_symbol_if_missing(
        sch_data,
        lib_data,
        symbol_name=f'{selected_inductor}', 
        lib_name='ProDoc_Sch-easyedapro_modified.kicad_sym'
    )

    insert_symbol_if_missing(
        sch_data,
        lib_data,
        symbol_name=f'{selected_resistor}', 
        lib_name='ProDoc_Sch-easyedapro_modified.kicad_sym'
    )

    insert_symbol_if_missing(
        sch_data,
        lib_data,
        symbol_name=f'{selected_resistor_v}', 
        lib_name='ProDoc_Sch-easyedapro_modified.kicad_sym'
    )

    insert_symbol_if_missing(
        sch_data,
        lib_data,
        symbol_name=f'{selected_fuse}', 
        lib_name='ProDoc_Sch-easyedapro_modified.kicad_sym'
    )

    insert_symbol_if_missing(
        sch_data,
        lib_data,
        symbol_name=f'{selected_ntc}', 
        lib_name='ProDoc_Sch-easyedapro_modified.kicad_sym'
    )
    # 全部修改完成后再保存一次
    modified_sch_text = dumps(sch_data)

    with open('output_proj.kicad_sch', 'w', encoding=detected_encoding) as f:
        f.write(modified_sch_text)

    # 最后转换编码
    convert_gbk_to_utf8("output_proj.kicad_sch", "output_proj.kicad_sch")

    result[8] = "output_proj.kicad_sch"
    return result





# if __name__ == "__main__":
    # result = f1("请设计一个电路，输入电压450V，输出电压220V，电路工作在3300W", "E:\Python New\DeltaCup LLM\pfc_project.kicad_sch")
    # print2file2file(result)

# 后台处理函数 (模拟实现)
# def f1(user_prompt: str, file_location: str, state="CONTINUE") -> list:
#     if state == "RESET":
#         return ["会话已重置", None]
    
#     if not file_location:
#         return ["错误：请先上传KiCad原理图", None]
    
#     if not user_prompt:
#         return ["错误：请输入指令", None]
    
#     if not file_location.lower().endswith(('.kicad_sch', '.sch')):
#         return ["错误：仅支持KiCad原理图文件(.kicad_sch)", None]
    
#     # 实际应用中这里会调用大模型处理电路图
#     try:
#         # 创建临时输出目录
#         output_dir = os.path.join(tempfile.gettempdir(), "kicad_output")
#         os.makedirs(output_dir, exist_ok=True)
        
#         # 创建新文件名 (实际应用应修改电路图)
#         new_filename = f"modified_{os.path.basename(file_location)}"
#         new_path = os.path.join(output_dir, new_filename)
        
#         # 复制文件作为"修改后"的版本
#         shutil.copy2(file_location, new_path)
        
#         return ["已更新器件参数，功率优化完成。点击下方按钮可查看修改后的电路图", new_path]
#     except Exception as e:
#         return [f"处理错误: {str(e)}", None]

@app.route('/')
def home():
    return app.send_static_file('index.html')
@app.route('/stream_log', methods=['GET'])
def stream_log():
    try:
        with open('./LLM_Buffer.txt', 'r', encoding='utf-8') as f:
            lines = f.readlines()
        response = jsonify({"log": lines})
        # 禁用缓存
        response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
        response.headers['Pragma'] = 'no-cache'
        response.headers['Expires'] = '0'
        return response
    except FileNotFoundError:
        return jsonify({"log": []})
@app.route('/upload', methods=['POST'])
def upload_file():
    # 获取会话ID
    session_id = request.headers.get('X-Session-ID')
    if not session_id:
        session_id = str(uuid.uuid4())
    
    # 清除之前的文件
    if session_id in session_data:
        if 'uploaded_file' in session_data[session_id]:
            try:
                if os.path.exists(session_data[session_id]['uploaded_file']):
                    os.unlink(session_data[session_id]['uploaded_file'])
            except:
                pass
    
    # 创建会话数据
    if session_id not in session_data:
        session_data[session_id] = {
            'uploaded_file': None,
            'output_file': None,
            'response_buffer': []
        }
    
    # 保存上传的文件
    if 'file' not in request.files:
        return jsonify({"error": "未提供文件"}), 400
        
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "未选择文件"}), 400

    try:
        # 保存到临时目录
        temp_dir = tempfile.mkdtemp()
        file_path = os.path.join(temp_dir, file.filename)
        file.save(file_path)
        
        # 更新会话数据
        session_data[session_id]['uploaded_file'] = file_path
        session_data[session_id]['filename'] = file.filename
        
        return jsonify({
            "session_id": session_id,
            "filename": file.filename,
            "message": "文件上传成功"
        })
    except Exception as e:
        return jsonify({"error": f"上传失败: {str(e)}"}), 500

@app.route('/submit', methods=['POST'])
def submit():
    session_id = request.headers.get('X-Session-ID')
    if not session_id:
        # 第一次提交，生成一个固定会话
        session_id = str(uuid.uuid4())

    if session_id not in session_data:
        # 伪造一条会话记录
        session_data[session_id] = {
            'uploaded_file': None,
            'output_file': None,
            'response_buffer': []
        }
    
    data = request.json
    if not data or 'prompt' not in data:
        return jsonify({"error": "需要输入提示词"}), 400
    
    # 清空之前的响应
    session_data[session_id]['response_buffer'] = []
    
    # 处理请求
    user_prompt = data['prompt']
    file_path = r"C:\Users\Neo\Desktop\Python\DeltaCup\kicad_assistant\pfc_project.kicad_sch"
    
    # 调用处理函数
    response, mos_ans,cap_ans,ind_ans,res_ans,resv_ans,fus_ans,ntc_ans,output_file,output_pdf_file = f1(user_prompt, file_path, r'C:\Users\Neo\Desktop\Python\DeltaCup\kicad_assistant\pfc_selection_report.pdf')
    
    # 更新会话数据
    session_data[session_id]['response_buffer'] = [response]
    session_data[session_id]['output_file'] = output_file
    session_data[session_id]['pdf_file'] = r'C:\Users\Neo\Desktop\Python\DeltaCup\kicad_assistant\pfc_selection_report.pdf'
    pdf_filename = os.path.basename(output_pdf_file) if output_pdf_file else None
    print2file(f'PDF PATH:{output_pdf_file}')
    return jsonify({"status": "处理中", "response": response, "pdf_filename": pdf_filename})

@app.route('/poll', methods=['GET'])
def poll_response():
    session_id = request.headers.get('X-Session-ID')
    if not session_id or session_id not in session_data:
        return jsonify({"error": "无效会话ID"}), 400

    buffer = session_data[session_id].get('response_buffer', [])
    output_file = session_data[session_id].get('output_file')
    pdf_file = session_data[session_id].get('pdf_file')

    output_filename = os.path.basename(output_file) if output_file else None
    pdf_filename = os.path.basename(pdf_file) if pdf_file and os.path.exists(pdf_file) else None

    return jsonify({
        "buffer": buffer,
        "output_filename": output_filename,
        "pdf_filename": pdf_filename  # ✅  None 时前端不会显示
    })

@app.route('/open_pdf', methods=['POST'])
def open_pdf():
    session_id = request.headers.get('X-Session-ID')
    if not session_id or session_id not in session_data:
        return jsonify({"error": "无效会话"}), 400
    
    # 获取会话中存储的PDF路径
    pdf_file = session_data[session_id].get('pdf_file')
    if not pdf_file or not os.path.exists(pdf_file):
        return jsonify({"error": "PDF文件不存在"}), 404
    
    try:
        # 调用系统默认程序打开PDF（Windows用start，mac用open，Linux用xdg-open）
        if os.name == 'nt':
            os.startfile(pdf_file)  # Windows
        elif os.name == 'posix':
            subprocess.call(['open' if sys.platform == 'darwin' else 'xdg-open', pdf_file])  # Mac/Linux
        return jsonify({"status": "已尝试打开PDF文件"})
    except Exception as e:
        return jsonify({"error": f"打开PDF失败: {str(e)}"}), 500
    
@app.route('/reset', methods=['POST'])
def reset():
    session_id = request.headers.get('X-Session-ID')
    if session_id and session_id in session_data:
        try:
            # 清理文件
            if 'uploaded_file' in session_data[session_id]:
                path = session_data[session_id]['uploaded_file']
                if path and os.path.exists(path):
                    os.unlink(path)
            if 'output_file' in session_data[session_id]:
                path = session_data[session_id]['output_file']
                if path and os.path.exists(path):
                    os.unlink(path)
            if 'pdf_file' in session_data[session_id]:
                path = session_data[session_id]['pdf_file']
                if path and os.path.exists(path):
                    os.unlink(path)
        except Exception as e:
            print2file("清理文件失败:", e)
        finally:
            # 安全删除
            session_data.pop(session_id, None)

    # 清空日志
    try:
        with open('./LLM_Buffer.txt', 'w', encoding='utf-8') as f:
            f.write('')
    except:
        pass

    return jsonify({"status": "会话已重置"})
@app.route('/download', methods=['GET'])
def download_file():
    session_id = request.headers.get('X-Session-ID')
    if not session_id or session_id not in session_data:
        return jsonify({"error": "无效会话ID"}), 400
    
    output_file = session_data[session_id].get('output_file')
    if not output_file or not os.path.exists(output_file):
        return jsonify({"error": "文件不存在"}), 404
    
    filename = os.path.basename(output_file)
    directory = os.path.dirname(output_file)
    
    return send_from_directory(
        directory=directory,
        path=filename,
        as_attachment=True
    )
import subprocess

@app.route('/open_file', methods=['POST'])
def open_file():
    session_id = request.headers.get('X-Session-ID')
    if not session_id or session_id not in session_data:
        return jsonify({"error": "无效会话"}), 400

    output_file = session_data[session_id].get('output_file')
    if not output_file or not os.path.exists(output_file):
        return jsonify({"error": "文件不存在"}), 404

    try:
        # 使用 eeschema.exe 打开文件
        subprocess.Popen([
            r"C:\Program Files\KiCad\9.0\bin\eeschema.exe",
            output_file
        ])
        return jsonify({"status": "已尝试打开文件"})
    except Exception as e:
        return jsonify({"error": f"打开失败: {str(e)}"}), 500
if __name__ == '__main__':
    with open('./LLM_Buffer.txt', 'w', encoding='utf-8') as f:
        f.write('')
    app.run(debug=True, port=5000)