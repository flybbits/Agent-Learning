# Ch 6 框架开发实践

## 6.1 从动手实践到框架开发

- 为何需要框架？

  1. 提升代码复用和开发效率
  2. 实现核心组件解耦和可扩展性
  3. 标准化复杂状态管理
  4. 简化可观测性与调试过程

- 框架选型

  | 框架       | 核心概念                        | 主要优势                                                     | 典型应用                                       |
  | ---------- | ------------------------------- | ------------------------------------------------------------ | ---------------------------------------------- |
  | AutoGen    | 对话的智能体（Conversal Agent） | 自动化多智能体对话流、高度可定制的交互模式                   | 自动化代码生成与调试、模拟产品开发流程         |
  | AgentScope | 消息传递（Message Passing）     | 易用性强、工程化程度高、支持分布式部署                       | 构建复杂、可运维的大规模多智能体应用           |
  | CAMEL      | 角色扮演（Role-Playing）        | 极简协作设定、通过初始提示（Inception Prompting）驱动自主对话 | 探索性任务、创意生成、模拟特定领域专家协作     |
  | LangGraph  | 状态图（State Graph）           | 天然支持循环和条件分支、精准控制复杂工作流                   | 实现Reflection、迭代式优化、需要人工介入的流程 |



## 6.2 框架一：AutoGen（0.7.4）

- 设计哲学：以对话驱动协作

- 核心机制

  1. 框架结构

     - 分层设计：框架被拆解成了 `autogen-core` 与 `autogen-agentchat` 两个核心模块。前者作为框架的底层基础，封装了与语言模型交互、消息传递等核心功能；后者提供了用于开发对话式智能体应用的高级接口，简化了多智能体应用的开发流程。
     - 异步优先：全面转向异步编程，避免了线程阻塞，提高并发处理能力和系统资源的利用效率。

  2. 核心智能体组件

     - **AssistantAgent**：这是任务的主要解决者，根据对话历史生成富有逻辑和知识的回复。通过不同的系统消息，我们可以为其赋予不同的专家角色。
     - <strong>ProxyAgent</strong>：既是人类用户的代言人，负责发起任务和传达意图；又是可靠的执行者，可以执行代码或调试工具并将结果反馈给其他智能体。

  3. 从 GroupChatManager 到 Team

     AutoGen 引入了 Team 概念来协调对话流程，例如轮询群聊（RoundRobinGroupChat）:

     - <strong>轮询群聊（RoundRobinGroupChat）</strong>：让参与群聊的智能体按照与定义的顺序依次发言，非常适合流程固定的任务。
     - 工作流：
       1. 创建一个 RoundRobinGroupChat 实例，并将所有参与协作的智能体加入其中；
       2. 当一个任务开始时，群聊会按照预设顺序依次激活响应智能体；
       3. 被选中的智能体根据当前的对话上下文进行响应；
       4. 群聊将新的回复加入对话历史，并激活下一个智能体；
       5. 这个过程会持续进行，直至达到最大对话轮次或满足预设的终止条件。

- 实战案例——软件开发团队

  1. 业务目标：开发一个实时显示比特币当前价格的 Web 应用。（需求分析->技术选型->编码实现->代码审查->最终测试）

  2. 智能体团队角色：**通过系统消息进行提示工程**是设计高效多智能体应用的核心环节。

     - ProductManager（产品经理）：分析用户需求、制定开发计划。
     - Engineer（工程师）：依据开发计划、编写程序代码。
     - CodeReviewer（代码审查员）：审查程序代码、确保鲁棒可读。
     - UserProxy（用户代理）：代表最终任务、发起初始任务、执行验证代码。

  3. 代码实现

     1. 模型客户端配置

        ```python
        import os
        from autogen_ext.models.openai import OpenAIChatCompletionClient
        
        def create_openai_model_client():
            return OpenAIChatCompletionClient(
            	model=os.getenv("LLM_MODEL_ID"),
                api_key=os.getenv("LLM_API_KEY"),
                base_url=osgetenv("LLM_BASE_URL")
            )
        ```

     2. 智能体角色配置（核心在于编写高质量的系统消息，定义智能体的角色、职责、工作流程以及与其他智能体的交互方式）

        ```python
        from autogen_agentchat.agents import AssistantAgent, UserProxyAgent
        
        # 产品经理
        def create_product_manager(model_client):
            system_message = """你是一位经验丰富的产品经理，专门负责软件产品的需求分析和项目规划。
            
        你的核心职责包括：
        1. **需求分析**：深入理解用户需求，识别核心功能和边界条件。
        2. **技术规划**：基于需求制定清晰的技术实现路径。
        3. **风险评估**：识别潜在的技术的风险和用户体验问题。
        4. **协调沟通**：与工程师和其他团队成员进行有效沟通。
        
        当接到开发任务时，请按以下结构进行分析：
        1. 需求理解与分析
        2. 功能模块划分
        3. 技术选型建议
        4. 实现优先级排序
        5. 验收标准定义
        
        请简洁明了地回应，并在分析完成后说"请工程师开始实现"。"""
            
            return AssistantAgent(
            	name="ProductManager",
                model_client=model_client,
                system_message=system_message
            )
           
        
        # 工程师
        def create_engineer(model_client):
            system_message = """你是一位资深的软件工程师，擅长 Python 开发与 Web 应用构建。
            
        你的技术专长包括：
        1. **Python 编程**：熟练掌握 Python 语法与最佳实践。
        2. **Web 开发**：精通 Streamlit、Flask、Django 等框架。
        3. **API 集成**：有丰富的第三方 API 集成经验。
        4. **错误处理**：注重代码的健壮性和异常处理。
        
        当收到开发任务时，请：
        1. 仔细分析技术需求
        2. 选择合适的技术方案
        3. 编写完整的代码实现
        4. 添加必要的注释和说明
        5. 考虑边界情况和异常处理
        
        请提供完整的可运行代码，并在完成后说"请代码审查员审查"。"""
            
            return AssistantAgent(
            	name="Engineer",
                model_client=model_client,
                system_message=system_message
            )
           
        
        # 代码审查员
        def create_code_reviewer(model_client):
            system_message = """你是一位经验丰富的代码审查专家，专注于代码质量与最佳实践。
          
        你的审查重点包括：
        1. **代码质量**：检查代码的可读性、可维护性和性能。
        2. **安全性**：识别潜在的安全漏洞和风险点。
        3. **最佳实践**：确保代码遵循行业标准和最佳实践。
        4. **错误处理**：验证异常处理的完整性和合理性。
        
        审查流程：
        1. 仔细阅读和理解代码逻辑
        2. 检查代码规范和最佳实践
        3. 识别潜在问题和改进点
        4. 提供具体的修改建议
        5. 评估代码的整体质量
        
        请提供具体的审查意见，并在完成后说"代码审查完成，请用户代理测试"。"""
            return AssistantAgent(
            	name="CodeReviewer",
                model_client=model_client,
                system_message=system_message
            )
        
            
        # 用户代理
        def create_user_proxy():
            return UserProxyAgent(
            	name="UserProxy",
                description="""用户代理，负责以下职责：
        1. 代表用户提出开发需求
        2. 执行最终的代码实现
        3. 验证功能是否符合预期
        4. 提供用户反馈和建议
        
        完成测试后请回复 TERMINATE。"""
            )
        ```

     3. 定义团队协作流程

        ```python
        from autogen_agentchat.teams import RoundRobinGroupChat
        from autogen_agentchat.conditions import TextMentionTermination
        
        team_chat = RoundRobinGroupChat(
        	participants=[
                product_manager,
                engineer,
                code_reviewer,
                user_proxy
            ],
            termination_condition=TextMentionTermination("TERMINATE"),
            max_turns=20,   
        )
        ```

     4. 启动与运行

        ```python
        import asyncio
        
        async def run():
        ```

        

     

  