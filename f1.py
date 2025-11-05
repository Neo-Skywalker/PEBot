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
from pydantic import BaseModel
from sexpdata import loads, dumps, Symbol as SexpSymbol
import skip
from skip import Schematic
import chardet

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
    mosfet_model: Optional[str]
    capacitor_model: Optional[str]
    capacitor_capacitance_rating: Optional[float]
    capacitor_voltage_rating: Optional[float]
    mosfet_voltage_rating: Optional[float]
    mosfet_current_rating: Optional[float]
    lcsc_code: Optional[str]
    inductor_model: Optional[str]
    inductor_inductance_rating: Optional[float]
    selection_reason: Optional[str]
    passed_check: Optional[bool]
    output: Optional[str]

# 记录state中变量变化的装饰器定义
def track_state_diff(func):
    def wrapper(state: AgentState) -> AgentState:
        before = dict(state)
        result = func(state)
        after = dict(result)

        added_keys = [k for k in after if k not in before]
        removed_keys = [k for k in before if k not in after]
        changed_keys = [k for k in after if k in before and before[k] != after[k]]

        print(f"\n[{func.__name__}] STATE DIFF")
        if added_keys:
            print("  Added keys:", added_keys)
        if removed_keys:
            print("  Removed keys:", removed_keys)
        if changed_keys:
            print("  Changed keys:", changed_keys)
        return result
    return wrapper

# 第一个节点函数，提取自然语言输入中的电路参数
@track_state_diff
def parse_input_with_llm(state: dict) -> dict:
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
    - 如果用户未提供某项信息、表达模糊或无法确定，请将对应字段填为 null（即 Python 中的 None，JSON 中的 null）。
    - 不要进行推测、补全或默认值。
    - 请严格输出 JSON 格式，不添加其他说明或注释。

    用户需求如下：
    {input}
    """)

    # 构建 chain
    parser = JsonOutputParser(pydantic_object=ParsedInput)
    parse_chain: Runnable = input_prompt | llm | parser

    # 检查用户输入是否有效，默认设为无效
    state["if_input_valid"] = False

    try:
        parsed: dict = parse_chain.invoke({"input": state["input"]})
        print(f"✅ 提取结果: {parsed}")  
    except Exception as e:
        state["parse_error"] = str(e)
        return state

    # 判断每个字段是否是有效数值
    required_fields = ["power_kw", "voltage_out_v", "voltage_ac_rms_v"]
    valid = all(
        key in parsed and isinstance(parsed[key], (float, int)) and parsed[key] > 0
        for key in required_fields
    )

    # 更新状态
    if valid:
        state.update(parsed)
        state["if_input_valid"] = True

    print(state)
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
    print("接收到的状态：", state)
    parsed = {
    "power_kw": state.get("power_kw"),
    "voltage_out_v": state.get("voltage_out_v"),
    "voltage_ac_rms_v": state.get("voltage_ac_rms_v"),
    }

    result_1 = calculate.invoke(parsed) # 计算MOSFET电压电流
    print("result_1:", result_1)

    vc = extract_voltage_and_current(result_1)
    state.update(vc)

    result_2 = calculate_capacitance.invoke(parsed) # 计算电容容值
    print("result_2:", result_2)

    state["capacitance"] = extract_number(result_2)

    result_3 = calculate_Inductance.invoke(parsed) # 计算电感感值
    print("result_3:", result_3)

    state["inductance"] = extract_number(result_3)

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
        if unit:
            unit = unit.lower()
            if unit == 'mf':
                val *= 1e-3
            elif unit in ('μf', 'uf'):
                val *= 1e-6
        result["capacitor_capacitance_rating"] = val
    else:
        result["capacitor_capacitance_rating"] = None

    print("电容容值:", result["capacitor_capacitance_rating"])

    # 电容额定电压
    cap_volt = re.search(r"电容.*额定电压[:：]?\s*([\d\.]+)\s*V", clean_response)
    result["capacitor_voltage_rating"] = float(cap_volt.group(1)) if cap_volt else None

    # LCSC 编码
    lcsc_code = re.search(r"LCSC编码[:：]?\s*(C\d+)", clean_response)
    result["lcsc_code"] = lcsc_code.group(1) if lcsc_code else None

    # print("lcsc_code:", type(result["lcsc_code"]))  # 确保 lcsc_code 是字符串
    # print("capacitor_capacitance_rating:", type(result["capacitor_capacitance_rating"]))  # 确保 mosfet_model 是字符串
    # 选型理由（提取“选型理由”开始到下一个标题或文末）
    selection_reason = re.search(r"选型理由[:：]?\s*([\s\S]+?)(?:\n#+|\Z)", clean_response)
    result["selection_reason"] = selection_reason.group(1).strip() if selection_reason else None

    inductor_model = re.search(r"电感型号[:：]?\s*([^\n\r]+)", clean_response)
    result["inductor_model"] = inductor_model.group(1).strip() if inductor_model else None

    # 提取电感感值
    cap_cap = re.search(r"电感额定感值[:：]?\s*([\d\.]+)\s*(μH|uH|mH)?", clean_response, re.IGNORECASE)
    if cap_cap:
        val = float(cap_cap.group(1))
        unit = cap_cap.group(2)
        if unit:
            unit = unit.lower()
            if unit == 'mh':
                val *= 1e-3
            elif unit in ('μh', 'uh'):
                val *= 1e-6
        result["inductor_inductance_rating"] = val
    else:
        result["inductorr_inductance"] = None


    return result

# 第三个节点函数，deepseek根据计算结果选型，并记录迭代次数
@track_state_diff
def select_devices(state: AgentState) -> AgentState:
    # 初始化或自增迭代计数器
    state["iteration_count"] = state.get("iteration_count") + 1
    print(f"第 {state['iteration_count']} 次选型尝试")

    # 构建 LLM prompt
    prompt = (
        f"你是负责 PFC 电路硬件 BOM 选型的工程师，请根据给定的电压、电流、所需电容值、所需电感值，推荐具体型号（包含LCSC编码），不得省略任何字段：\n"
        f"电压：{state['voltage']} V\n"
        f"电流：{state['current']} A\n"
        f"容值：{state['capacitance']} F\n"
        f"感值：{state['inductance']} H\n"
        f"请严格按照如下格式输出：\n"
        f"- MOSFET型号: xxx\n"
        f"- MOSFET额定电压: xxx V\n"
        f"- MOSFET额定电流: xxx A\n"
        f"- 电容型号: xxx\n"
        f"- 电容额定容值: xxx F\n"
        f"- LCSC编码: xxx\n"
        f"- 电感型号: xxx\n"
        f"- 电感额定感值: xxx H\n"
        f"- 选型理由: xxx"
    )

    # 调用 LLM
    response = llm.invoke(prompt).content
    print("LLM Response:", response)

    # 提取并更新字段
    extracted = extract_fields(response)
    state.update(extracted)

    print("更新后状态:", state)
    return state

# 第四个节点函数，比对llm的选型结果和计算结果，判断选型是否合理
@track_state_diff
def compare_ratings(state: AgentState) -> AgentState:
    # print("接收到的状态：",state)
    mosfet_voltage = state.get("mosfet_voltage_rating")
    mosfet_current = state.get("mosfet_current_rating")
    capacitor_capacitance = state.get("capacitor_capacitance_rating")
    inductor_inductance = state.get("inductor_inductance_rating")
    print("MOSFET 电压:", mosfet_voltage, "MOSFET 电流:", mosfet_current, "电容容值:", capacitor_capacitance)

    if mosfet_voltage is None:
        mosfet_voltage = 0.1
    if mosfet_current is None:
        mosfet_current = 0.1
    if capacitor_capacitance is None:
        capacitor_capacitance = 0.1
    if inductor_inductance is None:
        inductor_inductance = 0.1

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
    # print("电感检查结果：", inductor_check)

    state["voltage_check"] = voltage_check
    state["current_check"] = current_check
    state["capacitance_check"] = cap_check
    state["inductor_check"] = inductor_check
    state["passed_check"] = voltage_check and current_check and cap_check and inductor_check
    print("比较结果:", state["passed_check"])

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

        # 构造最终输出
        state["output"] = (
            f"MOSFET型号: {mosfet_model}\n"
            f"电容型号: {capacitor_model}\n"
            f"容值: {capacitance_rating} F\n"
            f"LCSC编码: {lcsc_code}\n"
            f"电感型号: {inductor_model}\n"
            f"电感额定感值: {inductor_inductance_rating} H"
        )
    else:
        state["output"] = "当前选型未通过校验，请重新选择器件。"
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

workflow.add_edge("final_output", END)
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
        print("❌ 错误：不是有效的 kicad_symbol_lib 文件结构。")
        return

    lib_content = sexp[0]  # kicad_symbol_lib 的内容列表

    header_items = []
    modified_symbols = []

    def rename_symbol_in_subtree(symbol_item, old_name, new_name):
        """递归修改符号和子符号的名字"""
        # 修改顶层符号
        symbol_name = str(symbol_item[1])
        if old_name in symbol_name:
            print(f"✅ 找到符号: {symbol_name}，修改为: {new_name}")
            symbol_item[1] = f"{new_name}"

        # 修改子符号（如果有的话）
        for sub_item in symbol_item[2:]:  # 如果有子符号，就遍历它们
            if isinstance(sub_item, list) and sub_item[0] == SexpSymbol("symbol"):
                rename_symbol_in_subtree(sub_item, old_name, f"{new_name}_1_0")

    # 遍历库内容，处理顶层符号和子符号
    for item in lib_content[1:]:  # 跳过 kicad_symbol_lib
        if isinstance(item, list) and item[0] == SexpSymbol("symbol"):
            rename_symbol_in_subtree(item, old_name, new_name)
            modified_symbols.append(item)
        else:
            header_items.append(item)

    if not modified_symbols:
        print("⚠️ 没找到任何包含匹配的 symbol。")
        return

    # 构造新的 sexp 树结构
    new_sexp = [SexpSymbol("kicad_symbol_lib")] + header_items + modified_symbols

    # 写入格式化内容
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(format_sexp(new_sexp))

    print(f"✅ 已写入包含修改内容的文件：{out_path}")


# 找到元件库中需要被修改的内容
def find_lib_symbols_section(sch_data):
    for item in sch_data:
        if isinstance(item, list) and item and item[0] == SexpSymbol('lib_symbols'):
            print(f"找到 (lib_symbols) section ✅")
            return item
    raise ValueError('未找到 (lib_symbols) section ❌')

# 判断元件库中是否已有指定元件
def is_symbol_in_lib(lib_symbols, lib_symbol_name):
    for item in lib_symbols[1:]:
        # print(item[1])
        if isinstance(item, list) and item[0] == SexpSymbol('symbol'):
            if item[1] == lib_symbol_name:
                return True
    return False

# 提取出元件库中的元件信息
def extract_symbol_from_library(library_data, symbol_name):
    for item in library_data:
        if isinstance(item, list) and item and item[0] == SexpSymbol('symbol'):
            if item[1] == symbol_name:
                print(f"找到符号: {item[1]}")
                return item
    raise ValueError(f'Symbol {symbol_name} not found in library.')

# 修改元件名
def modify_symbol_name_in_list(symbol_list, lib_name):
    if symbol_list and symbol_list[0] == SexpSymbol('symbol'):
        old_name = symbol_list[1]
        symbol_list[1] = f'{lib_name}:{old_name}'
        print(f"已将符号名从 {old_name} 改为 {symbol_list[1]}")
    else:
        raise ValueError('这个不是一个(symbol ...)结构，不能直接改名字')

# 在原理图中插入修改后的元件
def insert_symbol_if_missing(sch_data, library_data, symbol_name, lib_name):
    lib_symbols = find_lib_symbols_section(sch_data)
    full_lib_symbol_name = f"{lib_name}:{symbol_name}"

    if is_symbol_in_lib(lib_symbols, full_lib_symbol_name):
        print(f"Symbol {full_lib_symbol_name} already exists, skip.")
        return

    # 提取库里的symbol
    symbol_data = extract_symbol_from_library(library_data, symbol_name)
    modify_symbol_name_in_list(symbol_data, lib_name)
    print(f"Extracted symbol data for {symbol_name} from library.")

    lib_symbols.append(symbol_data)
    print(f"Inserted {full_lib_symbol_name} into schematic.")
    if is_symbol_in_lib(lib_symbols, full_lib_symbol_name):
        print(f"Symbol {full_lib_symbol_name} already exists, skip.")


# 更新元件信息
def update_lib_id_in_raw(symbol, new_lib_id):
    found = False
    for item in symbol.raw:
        if isinstance(item, list) and len(item) == 2:
            if item[0] == SexpSymbol("lib_id"):
                print(f"🛠 正在更新 lib_id：{item[1]} -> {new_lib_id}")
                item[1] = new_lib_id
                symbol.lib_id = new_lib_id  # 更新 skip 的缓存
                found = True
                break

    if not found:
        # 如果没有找到 lib_id，需要新加一个
        print(f"⚠️ 没找到 lib_id，自动添加：{new_lib_id}")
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
            print(f"属性 {name} 已更新为 {value}")
            return
    # 如果不存在该字段，添加新的属性
    symbol.property.append(skip.Property(name, value))
    print(f"属性 {name} 已添加并设置为 {value}")


# 前端后端交互

def f1(user_prompt: str, file_location: str) -> List[str]:

    """
    Input :
        user_input:用户关于所选电路的功率参数的说明
        file_location: pfc.kicad_sch所在的文件路径
    Output:
        List[0]: LLM输出的自然语言回答，例如“好的，我已经帮您完成器件选型和替换”
        List[1]:被修改后的新文件所在的文件路径
    """

    #其他要求:具备一定的鲁棒性，如果用户输入的是不相关的文字，函数应当能在List[0]中告知用户输入
    #不相关，此时List[1]固定为None。

    result = ["", None]

    initial_state = {"input": user_prompt, "iteration_count": 0}
    final_state = graph.invoke(initial_state)

    # ✅ 检查输入是否有效
    if not final_state.get("if_input_valid", False):
        result[0] = "⚠️ 抱歉，无法识别您的输入或您的输入不完整，请提供明确的电路参数（包含功率等级、输入电压输出电压）。"
        result[1] = None
        return result

    selected_mosfet = final_state["mosfet_model"]
    selected_capacitor = final_state["capacitor_model"]
    c_value = final_state["capacitor_capacitance_rating"]
    c_LCSC = final_state["lcsc_code"]
    selected_inductor = final_state["inductor_model"]
    l_value = final_state["inductor_inductance_rating"]

    result[0] = final_state["selection_reason"]

    old_symbol_name = "C3M0021120K"
    new_symbol_name = f"{selected_mosfet}"

    old_symbol_name_C = "ST-50470UF450V01EC4326"
    new_symbol_name_C = f"{selected_capacitor}"

    old_symbol_name_l = "PQ59电感"
    new_symbol_name_l = f"{selected_inductor}"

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

    # 加载主 schematic 文件
    sch = Schematic(file_location)
    print("文件加载成功！")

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
            print(f"\n✅ 找到器件: Value={val}, Reference={ref}")
            update_lib_id_in_raw(symbol, f"ProDoc_Sch-easyedapro_modified.kicad_sym:{selected_mosfet}")
            set_or_add_property(symbol, "Value", selected_mosfet)
            set_or_add_property(symbol, "Manufacturer_Part", selected_mosfet)
            set_or_add_property(symbol, "LCSC_Part_Name", selected_mosfet)
            print("🔍 所有属性：")
            for p in symbol.property:
                print(f"{p.name} = {p.value}")
            # print(f"{symbol.lib_id}")
            # print(symbol.s_expr)

        if ref == "C14" or ref == "C15" or ref == "C16":
            print(f"\n✅ 找到器件: Value={val}, Reference={ref}")
            update_lib_id_in_raw(symbol, f"ProDoc_Sch-easyedapro_modified.kicad_sym:{selected_capacitor}")
            set_or_add_property(symbol, "Value", f"{c_value}F")
            set_or_add_property(symbol, "Manufacturer_Part", selected_capacitor)
            set_or_add_property(symbol, "LCSC_Part_Name", c_LCSC)
            print("🔍 所有属性：")
            for p in symbol.property:
                print(f"{p.name} = {p.value}")
            # print(f"{symbol.lib_id}")
            # print(symbol.s_expr)

        if ref == "L4":
            print(f"\n✅ 找到器件: Value={val}, Reference={ref}")
            update_lib_id_in_raw(symbol, f"ProDoc_Sch-easyedapro_modified.kicad_sym:{selected_inductor}")
            set_or_add_property(symbol, "Value", f"{l_value}H")
            print("🔍 所有属性：")
            for p in symbol.property:
                print(f"{p.name} = {p.value}")
            # print(f"{symbol.lib_id}")
            # print(symbol.s_expr)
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

    # 全部修改完成后再保存一次
    modified_sch_text = dumps(sch_data)

    with open('output_proj.kicad_sch', 'w', encoding=detected_encoding) as f:
        f.write(modified_sch_text)

    # 最后转换编码
    convert_gbk_to_utf8("output_proj.kicad_sch", "output_proj.kicad_sch")

    result[1] = "output_proj.kicad_sch"
    return result

if __name__ == "__main__":
    result = f1("请设计一个电路，输入电压450V，输出电压220V，电路工作在3300W", "D:\T-3春\台达杯\简单框架\后端\pfc_project.kicad_sch")
    print(result)
