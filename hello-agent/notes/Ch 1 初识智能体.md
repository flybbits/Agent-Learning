# Ch 1 初识智能体

## 1.1 什么是智能体

- 智能体：任何能够通过**传感器**感知其所处**环境**，并**自主**地通过**执行器**采取**行动**以达成特定目标的实体。

- 发展历史

  - 传统视角：反射智能体（基于规则）-基于模型的反射智能体（世界模型）-基于目标的智能体（更主动）-基于效用的智能体（多目标）-学习型智能体（强化学习）

  - LLM 驱动（核心不是开发、而是引导）

    | 对比维度 | 传统智能体                 | LLM 驱动的智能体             |
    | -------- | -------------------------- | ---------------------------- |
    | 核心引擎 | 基于显式编程的**逻辑系统** | 基于预训练模型的**推理引擎** |
    | 知识来源 | 预定义的知识库             | 大量的非结构化数据           |
    | 处理指令 | 精确的命令                 | 语义层级高、模糊的自然语言   |
    | 工作模式 | 确定性的、可预测的         | 概率性的、生成式的           |
    | 泛化能力 | 弱、受限                   | 强、**涌现**                 |
    | 开发范式 | 规则设计、知识工程         | 微调优化、提示工程           |

- 类型

  - 内部架构维度
  - 决策时间维度——核心权衡：追求速度的<strong>反应性（Reactivity）</strong>与追求最优解的<strong>规划性（Deliberation）</strong>之间的平衡。
    - 反应式（Reactive）：速度快计算开销低，用于需要快速决策的动态场景。（如反射智能体与基于模型的智能体）
    - 规划式（Deliberative）：决策更优，能处理复杂的、需要长远眼光的任务。（如基于目标和基于效用的智能体）
    - 混合式（Hybrid）：分层设计混合架构。（如现代 LLM 智能体中“思考”阶段的审慎规划与“行动-观察”阶段的即时反应的融合）
  - 知识表示维度PEAS 模型
    - 符号主义（Symbolic）：快速、凭直觉、并行的思维
    - 亚符号主义（Sub-symbolic）：缓慢、有条理、基于逻辑的推理
    - 神经符号主义（Neuro-Symbolic）



## 1.2 智能体的构成与运行原理

+ 任务环境定义——**PEAS 模型**

  | 维度                | 描述                             |
  | ------------------- | -------------------------------- |
  | Performance（性能） | 预算成本下最优化（类似基于效用） |
  | Environment（环境） | 智能体所处的外部世界             |
  | Actuators（执行器） | 执行行动决策的工具               |
  | Sensors（传感器）   | 感知环境获取信息的工具           |

+ 任务环境特性：部分可观察、随机性、序贯性、动态性

+ 智能体运行机制——<strong>智能体循环（Agent Loop）</strong>

  1. <strong>感知（Perception)</strong>：智能体通过传感器接收来自环境的输入信息，**即观察（Observation）**。
  2. <strong>思考（Thought)</strong>：智能体在接收观察后进入核心决策阶段：
     + **规划（Planning）**：智能体基于当前观察与内部记忆更新对任务与环境的理解，并制定或调整一个行动计划。
     + **工具选择（Tool Selection）**：智能体根据新计划从可用工具库中选择最适合用来执行下一步骤的工具，并确定调用该工具所需的具体参数。
  3. <strong>行动（Action）</strong>：智能体通过执行器执行具体动作从而对环境施加影响，引起环境的状态变化产生新的观察。

+ 智能体感知行动——**交互协议（Interaction Protocol）**

  ​        为了让 LLM 能有效驱动 Agent Loop，我们需要用一份协议规范其与环境之间的信息交互。这份协议体现在智能体**每次输出的结构化定义**上——即输出不再是输入那种自然语言，而是一段遵循特定格式的文本。具体来说，模型在规划过程中输出：

  ```tex
  Thought: ...
  Action: tool_function(*args, **kwargs)
  ```

  而在行动执行后，环境会返回一个包含冗余信息的观察，作为智能体感知系统的 LLM 则负责将处理原始输出处理并封装成一段简洁清晰的自然语言，即观察：

  ```tex
  Observation: ...
  ```

  这段 `Observation` 将作为下一轮循环 LLM 的输入供其生成新的 `Thought` 和 `Action` 。 



## 1.3 动手实现第一个智能体（基于 Thought-Action-Observation 范式）

1. 准备工作（指令模板+工具定义）

   ```python
   # 指令模板
   AGENT_SYSTEM_PROMPT = """
   你是一位智能旅行助手。你的任务是分析用户的请求，并使用可用工具一步步地解决问题。
   
   # 可用工具:
   - `get_weather(city: str)`: 查询指定城市的实时天气。
   - `get_attraction(city: str, weather: str)`: 根据城市和天气搜索推荐的旅游景点。
   
   # 行动格式:
   你的回答必须严格遵循以下格式。首先是你的思考过程，然后是你要执行的具体行动。
   Thought: [这里是你的思考过程和下一步计划]
   Action: [这里是你要调用的工具，格式为function_name(arg_name="arg_value")]
   
   # 任务完成:
   当你收集到足够的信息，能够回答用户的最终问题时，你必须在`Action:`字段后使用`finish(answer="...")`来输出最终答案。
   
   请开始吧！
   """
   ```

2. 接入LLM

   ```python
   from openai import OpenAI
   class OpenAICompatibleClient:
       def __init__(self, base_url: str, api_key: str, model: str):
           self.model = model
           self.client = OpenAI.client(
           	base_url=base_url,
               api_key=api_key
           )
       def generate(self, system_prompt: str, prompt: str):
           print("正在调用LLM...")
           try:
               messages = [
                   {'role': 'system', 'content': system_prompt},
                   {'role': 'user', 'content': prompt}
               ]
               response = self.client.chat.completions.create(
               	model=self.model,
                   messages=messages,
                   stream=False
               )
               answer = response.choices[0].message.content
               print("LLM相应成功！")
               return answer
           except Exception as e:
               return f"错误：调用LLM服务时出错：{e}"
   ```

3. Agent Loop

   ```python
   import re
   import os
   
   # --- 1. 配置LLM Client ---
   API_KEY = os.environ.get("API_KEY")
   BASE_URL = os.environ.get("BASE_URL")
   MODEL_ID = os.environ.get("MODEL_ID")
   TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY")
   
   llm = OpenAICompatibleClient(model=MODEL, 
                                base_url=BASE_URL, 
                                api_key=API_KEY)
   
   # --- 2. 初始化 ---
   city = "武汉"
   user_prompt = f"您好，请帮我查询一下今天{city}的天气，然后根据天气推荐一个合适的旅游景点。"
   prompt_history = [f"用户请求: {user_prompt}"]
   print(f"用户输入: {user_prompt}\n" + '='*40)
   
   # --- 3. 主循环 ---
   for i in range(5):
       print(f"--- 循环{i + 1} ---\n")
       
       # 3.1 构建Prompt
       full_prompt = "\n".join(prompt_history)
       
       # 3.2 调用大模型思考
       llm_output = llm.generate(system_prompt=AGENT_SYSTEM_PROMPT, prompt=full_prompt)
       print(f"模型输出: \n{llm_output}\n")
       prompt_history.append(llm_output)
       
       # 3.3 解析并执行行动
       action_match = re.search(r"Action: (.*)", llm_output, re.DOTALL)
       if not action_match:
           print("解析错误：模型输出中未找到 Action。")
           break
       action_str = action_match.group(1).strip()
       if action_str.startswith("finish"):
           final_answer = re.search(r'finish\(answer="(.*)"\)', action_str).group(1)
           print(f"任务完成，最终答案: {final_answer}")
           break
       tool_name = re.search(r"(\w+)\(", action_str).group(1)
       args_str = re.search(r"\((.*)\)", action_str).group(1)
       kwargs = dict(re.findall(r'(\w+)="([^"]*)"', args_str))
       if tool_name in available_tools:
           observation = available_tools[tool_name](**kwargs)
       else:
           observation = f"错误：未定义的工具 '{tool_name}'"
   
       # 3.4. 记录观察结果
       observation_str = f"Observation: {observation}"
       print(f"{observation_str}\n" + "="*40)
       prompt_history.append(observation_str)
   ```



## 1.4 智能体应用的协作模式

- 两种协作模式

  1. 作为开发者工具，融入工作流（AI coding），如 GitHub Copilot 和 Cursor。

  2. 作为自主协作者，自动达成目标（Agent 框架）

     - 单智能体自主循环：早期的典型范式，核心是一个通用智能体通过“思考-规划-执行-观察”的闭环完成特定目标，如 AgentGPT。

     - 多智能体协作：当前最主流的方向，核心是通过模拟人类团队的协作模式来解决复杂问题。
       - 角色扮演式对话：为多个智能体设置不同的角色和沟通协议，让它们在同一一个结构化的对话中协同完成任务，如 CAMEL。
       - 组织化工作流：多个智能体模拟一个团队通过层级化或顺序化的方式协作，从而产出高质量的复杂成果，如 MetaGPT、CrewAI、AutoGen 和 AgentScope。

     - 高级控制流架构：侧重于为智能体提供更为强大的底层工程基础，如 LangGraph 将智能体的执行过程建模为状态图（State Graph）。

- 两个开发范式—— Workflow v.s Agent

  先上结论：**Workflow 是让 AI 严格遵循指令按部就班完成任务，而 Agent 则是赋予 AI 自由度去完成特定目标**。

  - Workflow：一种传统的自动化范式，核心是对一系列任务进行预定义的、结构化的编排，本质上是一个精确的、静态的流程图。
  - Agent：一个具备自主性的、以目标为导向的系统，能基于实时信息进行动态推理和决策。



