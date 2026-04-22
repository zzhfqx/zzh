import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
# print(f"\n添加：{str(Path(__file__).resolve().parent.parent)}\n")
# exit()

import requests
import json
import re
import time
import asyncio
import aiohttp
from json_repair import repair_json
from config.envConfig import env_config

USE_config = env_config.USE_config
# USE_config = "env_config"
# USE_config = "local_config"


class local_config:
    limit_token_force = 30000

    # ### **** YBJ ****
    # llm_backend_format = "openai"
    # llm_api_key = None
    # llm_url = 'http://10.50.1.13:2137/v1/chat/completions'    # Qwen3-235B
    # # llm_url = 'http://10.50.32.49:8081/v1/chat/completions' # Qwen3-Next
    # llm_model_name = 'gpt-4o-mini'

    # ### **** 硅基 ****
    # llm_backend_format = "openai"
    # # llm_api_key = "sk-qzploherkdfcyhbdlowbxkvullxlrcmnpgvnyznulpheijje"
    # # llm_api_key = "sk-dbzltpcntrepeslxfbthpoeptdrcsxzfrlhcboskrldzovqc"
    # llm_api_key = "sk-ffvtabwgxnakjchbfnzxwbxvpfwidjwmwmyvglkrhhsqgefd"
    # llm_url = "https://api.siliconflow.cn/v1/chat/completions"
    # # llm_model_name = "THUDM/GLM-4.1V-9B-Thinking"
    # # llm_model_name = "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B"
    # # llm_model_name = "THUDM/GLM-Z1-9B-0414"
    # # llm_model_name = "THUDM/GLM-4-9B-0414"
    # # llm_model_name = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
    # # llm_model_name = "Qwen/Qwen2.5-7B-Instruct"
    # # llm_model_name = "Qwen/Qwen3.5-4B"
    # llm_model_name = "Qwen/Qwen3-8B"
    
    ### **** Nvidia ****
    llm_backend_format = "openai"
    llm_api_key = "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"
    llm_url = "https://integrate.api.nvidia.com/v1/chat/completions"
    # llm_model_name = "qwen/qwen3-next-80b-a3b-thinking"
    llm_model_name = "qwen/qwen3-next-80b-a3b-instruct"

    llm_url_bigger = "https://integrate.api.nvidia.com/v1/chat/completions"
    llm_model_name_bigger = "qwen/qwen3-next-80b-a3b-instruct"



    # # ### **** Local_Ollama ****
    # llm_backend_format = "ollama"
    # llm_api_key = None
    # llm_url = 'http://172.22.244.139:18081/api/generate'
    # llm_model_name = "qwen3.5:9b"



if USE_config == "local_config":
    LLM_Backend_Format = local_config.llm_backend_format
    LLM_URL = local_config.llm_url
    LLM_Model_Name = local_config.llm_model_name
    LLM_API_Key = local_config.llm_api_key
    Limit_Token_Force = local_config.limit_token_force
if USE_config == "env_config":
    LLM_Backend_Format = env_config.llm_backend_format
    LLM_URL = env_config.llm_url
    LLM_Model_Name = env_config.llm_model_name
    LLM_API_Key = env_config.llm_api_key
    Limit_Token_Force = env_config.limit_token_force



class LLM:

    # 全局共享的异步 session（按需初始化）
    _async_session = None
    _session_lock = asyncio.Lock()

    def __init__(self, 
                 think=True, stream=False, print_chunk=True,
                 backend_format=LLM_Backend_Format,
                 llm_url=LLM_URL,
                 llm_model_name = LLM_Model_Name,
                 llm_api_key = LLM_API_Key
    ):
        # =======================================================================================
        self.think = think
        self.stream = stream
        self.print_chunk = print_chunk
        # =======================================================================================
        self.backend_format = backend_format
        self.url = llm_url
        self.model_name = llm_model_name
        self.api_key = llm_api_key
        self.headers = {"Accept": "text/event-stream" if self.stream else "application/json","Content-Type": "application/json"}
        self.headers.update({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {})
        if self.backend_format == "openai":
            self.payload = { 
                "model": self.model_name,
                # "do_sample":False,
                # "temperature":0.7,
                "stream":self.stream,
                "debug":False,
                "enable_thinking": self.think,
                # "seed":123,
                # "temperature": 0
            }



    async def __aenter__(self):
        # 可选：这里可以做初始化，但你的 session 是按需懒加载的，所以直接返回 self
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        # 退出时关闭全局共享的 session
        await self.close_async_session()
    




    def _rm_think(self, text):
        cleaned = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
        return cleaned.strip()


    
    def generate_prompt(self, template, params):
        """生成 prompt"""
        try:
            return template.format(**params)
        except KeyError as e:
            raise KeyError(f"模板中使用的变量未提供: {e}")
        except Exception as e:
            raise Exception(f"生成 prompt 时出错: {e}")




    # ==================================
    # ============ 同步方法 ============
    # ==================================
    
    def _process_stream_sync(self, response):
        answer = ""
        reasoning = ""  # 推理过程
        has_started_reasoning = False
        has_ended_reasoning = False

        # 流式-结果处理
        for line in response.iter_lines():

            if not line:
                continue

            decoded_line = line.decode('utf-8').strip() # 字节转字符串
            
            # OpenAI格式-预处理
            if decoded_line.startswith("data: "):
                decoded_line = decoded_line[6:]   # 去掉 "data: "
            if not decoded_line or decoded_line == "[DONE]":
                continue

            try:
                json_data = json.loads(decoded_line)  # 字符串转json
            except json.JSONDecodeError:
                continue    # 跳过无效 JSON
            
            # 提取相应流式响应内容
            choices = json_data.get("choices")
            if not choices or not isinstance(choices, list):
                continue
            delta = choices[0].get("delta", {})
            if not isinstance(delta, dict):
                continue
            
            # ----------------------------------------------------------
            # 提取 'reasoning_content' (推理过程
            reasoning_chunk = delta.get("reasoning_content", "") or ""
            reasoning += reasoning_chunk

            # 提取 'content' (最终回答
            content_chunk = delta.get("content", "") or ""
            answer += content_chunk

            # ----------------------------------------------------------
            # 流式打印
            if self.print_chunk:
                # 打印 <think> 开始标签
                if reasoning_chunk and not has_started_reasoning:
                    print("<think>", flush=True)
                    has_started_reasoning = True
                # 打印 </think> 结束标签                    
                if content_chunk and has_started_reasoning and not has_ended_reasoning:
                    print("</think>", flush=True)
                    has_ended_reasoning = True
                if reasoning_chunk:
                    print(reasoning_chunk, end='', flush=True)
                if content_chunk:
                    print(content_chunk, end='', flush=True)

        if self.print_chunk:
            print() # 换行结束流式输出
        return answer, reasoning


    def call_llm_json(self, prompt, max_retries=10, retry_delay=1, bak_res=None):
        
        if len(prompt) > Limit_Token_Force:
            print(f"{'---'*20}\n！！！提示词超过阈值{Limit_Token_Force}，已截断\n{'---'*20}")
            prompt = prompt[:Limit_Token_Force]

        if not self.think:
            prompt = "/no_think\n" + prompt

        if bak_res is None:
            bak_res = {}

        # 构建请求数据
        request_data = self.payload.copy()
        request_data["messages"] = [{"role": "user", "content": prompt}]
        # if self.backend_format == "ollama":
        #     request_data["format"] = "json"


        # 带重试调用
        for attempt in range(max_retries + 1):
            try:
                
                with requests.post(self.url, headers=self.headers, json=request_data, stream=self.stream) as response:
                    if response.status_code != 200:
                        raise Exception(f"HTTP {response.status_code}: {response.text}")

                    if self.stream:   
                        # 流式-结果处理
                        answer, reasoning = self._process_stream_sync(response)
                    else: 
                        # 非流式-结果处理
                        result = response.json()
                        answer = result["choices"][0]["message"]["content"].strip() # OpenAI格式

                    # 清理内容 + Json修复
                    answer = self._rm_think(answer)
                    fixed_json_str = repair_json(answer)
                    result = json.loads(fixed_json_str)
                    return result

            except Exception as e:
                print(f"第 {attempt + 1} 次尝试失败: {e}")
                if attempt < max_retries:
                    time.sleep(retry_delay)
                    print(f"开始第 {attempt + 2} 次调用LLM...")
                else:
                    print("已达到最大重试次数，调用最终失败。")
                    break

        return bak_res  # 所有尝试都失败，返回默认值


    def call_llm_com(self, prompt):

        if len(prompt) > Limit_Token_Force:
            print(f"{'---'*20}\n！！！提示词超过阈值{Limit_Token_Force}，已截断\n{'---'*20}")
            prompt = prompt[:Limit_Token_Force]

        if not self.think:
            prompt = "/no_think\n" + prompt

        # 构建请求数据
        request_data = self.payload.copy()
        request_data["messages"] = [{"role": "user", "content": prompt}]

        try:
            with requests.post(self.url, headers=self.headers, json=request_data, stream=self.stream) as response:
                if response.status_code != 200:
                    raise Exception(f"HTTP {response.status_code}: {response.text}")

                if self.stream:
                    # 流式-结果处理
                    answer, reasoning = self._process_stream_sync(response)
                else:
                    # 非流式-结果处理
                    result = response.json()
                    answer = result["choices"][0]["message"]["content"].strip()   # OpenAI格式

                # 清理内容
                answer = self._rm_think(answer).strip()
                return answer
        except Exception as e:
            print(f"[Error] LLM call failed: {e}")
            # return ""
            return f"[Error] LLM call failed: {e}"




    # ==================================
    # === 异步方法（复用全局 session）====
    # ==================================
    @classmethod
    async def get_async_session(cls):
        if cls._async_session is None:
            async with cls._session_lock:
                if cls._async_session is None:
                    connector = aiohttp.TCPConnector(limit=100, limit_per_host=20)
                    cls._async_session = aiohttp.ClientSession(
                        connector=connector,
                        # timeout=aiohttp.ClientTimeout(total=60)   # 设置60s超时
                        timeout=aiohttp.ClientTimeout(total=None)   # 不设置超时
                    )
        return cls._async_session

    @classmethod
    async def close_async_session(cls):
        if cls._async_session:
            await cls._async_session.close()
            cls._async_session = None


    async def _process_stream_async(self, response):
        answer = ""
        reasoning = ""    # 推理过程
        has_started_reasoning = False
        has_ended_reasoning = False

        # 流式-结果处理
        async for line_bytes in response.content:
            line = line_bytes.decode('utf-8').strip()   # 字节转字符串
            # OpenAI格式-预处理
            if line.startswith("data: "):
                line = line[6:]   # 去掉 "data: "
            if not line or line == "[DONE]":
                continue

            try:
                json_data = json.loads(line)    # 字符串转json
            except json.JSONDecodeError:
                continue    # 跳过无效 JSON
            
            # 提取相应流式响应内容
            choices = json_data.get("choices")
            if not choices or not isinstance(choices, list):
                continue
            delta = choices[0].get("delta", {})
            if not isinstance(delta, dict):
                continue
            
            # ----------------------------------------------------------
            # 提取 'reasoning_content' (推理过程
            reasoning_chunk = delta.get("reasoning_content", "") or ""
            reasoning += reasoning_chunk

            # 提取 'content' (最终回答
            content_chunk = delta.get("content", "") or ""
            answer += content_chunk

            # ----------------------------------------------------------
            # 流式打印
            if self.print_chunk:
                # 打印 <think> 开始标签
                if reasoning_chunk and not has_started_reasoning:
                    print("<think>", flush=True)
                    has_started_reasoning = True
                # 打印 </think> 结束标签
                if content_chunk and has_started_reasoning and not has_ended_reasoning:
                    print("</think>", flush=True)
                    has_ended_reasoning = True
                
                if reasoning_chunk:
                    print(reasoning_chunk, end='', flush=True)
                if content_chunk:
                    print(content_chunk, end='', flush=True)

        if self.print_chunk:
            print() # 换行结束流式输出
        return answer, reasoning


    async def acall_llm_json(self, prompt, max_retries=10, retry_delay=1, bak_res=None):

        if len(prompt) > Limit_Token_Force:
            print(f"{'---'*20}\n！！！提示词超过阈值{Limit_Token_Force}，已截断\n{'---'*20}")
            prompt = prompt[:Limit_Token_Force]


        if not self.think:
            prompt = "/no_think\n" + prompt
        if bak_res is None:
            bak_res = {}

        # 构建请求数据
        request_data = self.payload.copy()
        request_data["messages"] = [{"role": "user", "content": prompt}]
        # if self.backend_format == "ollama":
        #     request_data["format"] = "json"


        for attempt in range(max_retries + 1):
            try:
                session = await self.get_async_session()
                async with session.post(self.url, headers=self.headers, json=request_data) as response:
                    if response.status != 200:
                        raise Exception(f"HTTP {response.status}: {await response.text()}")

                    if self.stream:
                        answer, _ = await self._process_stream_async(response)
                    else:
                        result = await response.json()
                        answer = result["choices"][0]["message"]["content"].strip()

                    answer = self._rm_think(answer)
                    fixed_json_str = repair_json(answer)
                    result = json.loads(fixed_json_str)
                    return result

            except Exception as e:
                print(f"第 {attempt + 1} 次尝试失败: {e}")
                if attempt < max_retries:
                    await asyncio.sleep(retry_delay)
                else:
                    print("已达到最大重试次数，调用最终失败。")
                    break
        return bak_res


    async def acall_llm_com(self, prompt, max_retries=3):

        if len(prompt) > Limit_Token_Force:
            print(f"{'---'*20}\n！！！提示词超过阈值{Limit_Token_Force}，已截断\n{'---'*20}")
            prompt = prompt[:Limit_Token_Force]

        if not self.think:
            prompt = "/no_think\n" + prompt

        # 构建请求数据
        request_data = self.payload.copy()
        request_data["messages"] = [{"role": "user", "content": prompt}]
        # if self.backend_format == "ollama":
        #     request_data["format"] = "json"

        for attempt in range(max_retries + 1):
            try:
                session = await self.get_async_session()
                async with session.post(self.url, headers=self.headers, json=request_data) as response:

                    if response.status == 429:
                        # 触发限流，准备重试
                        if attempt < max_retries:
                            error_detail = await response.text()
                            print(f"[Rate Limit] 触发429限流 (retry {attempt + 1}/{max_retries}) response: {error_detail}")
                            print(f"正在等待60s重试...")
                            await asyncio.sleep(60) # 等待60s重试
                            continue
                        else:
                            raise Exception(f"HTTP 429: 已达到最大重试次数")

                    if response.status != 200:
                        error_detail = await response.text()
                        raise Exception(f"HTTP {response.status}: {error_detail}")

                    if self.stream:
                        answer, _ = await self._process_stream_async(response)
                    else:
                        result = await response.json()
                        answer = result["choices"][0]["message"]["content"].strip()

                    # 清理内容
                    answer = self._rm_think(answer).strip()
                    return answer
                
            except Exception as e:  
                import traceback
                error_str = "".join(traceback.format_exception_only(type(e), e)).strip()
                msg = f"[Error] LLM call failed: {error_str}"
                print(msg)
                return msg
            








if __name__ == "__main__":


    prompt = """
# 角色与任务说明
你是金融监管部门的助手, 负责对金融机构报送文件中提取出的财务数据进行真实性与可靠性验证。

你的任务是：
请基于**提供的财务字段内容**，对机构报送文件的提取结果进行**逐项验证**，并生成一份结构清晰、结论明确的《财务数据验证报告》。

## 输出报告格式
```
1.总体结论
    - 包括机构报送数据可信度情况,禁止在本章节中提及外网数据缺失
2.逐项验证结果
    - 不要使用表格格式,用文字描述结果
    示例:
    1.资产总额
        - 机构报送的x年数据为x,与外网披露数据一致；
        - 机构报送的x年数据为x,与外网披露数据的x年数据x亿元存在约x元差异；
    ...
3.关键问题汇总
    总结数据不一致的字段, 注意仅需关注已有的机构报送数据，机构没有提供的数据不需要校验。
    注意:禁止在本章节中提及外网数据缺失
    示例:
     - x年的xxx存在差异: 机构报送数据为xxx, 外网披露数据为xxx, 存在约x元差异
     - ...
    
```

## 注意
- 忽略单位不一致问题如'元'、'万元'、'亿元',仅需关注真实数值
- 报告中禁止出现'天眼查'等具体名称, 应当使用如"根据外网公开数据..."
- 仅关注**最近三年**的数据, 禁止在生成的报告中提到四年数据

## 提供的财务字段内容
{'content': '## 资产总额\n\n| 年份 | 机构报送值 | 外网值 | 差异值 | 差异率 |\n| --- | --- | --- | --- | --- |\n| 2024 | 2212.09亿元 | 2212.09亿元 | 0.0亿元 | 0.0% |\n| 2023 | 2119.73亿元 | 2119.73亿元 | 0.0亿元 | 0.0% |\n\n## 净资产\n\n| 年份 | 机构报送值 | 外网值 | 差异值 | 差异率 |\n| --- | --- | --- | --- | --- |\n| 2024 | 837.42亿元 | 837.42亿元 | 0.0亿元 | 0.0% |\n| 2023 | 803.26亿元 | 803.26亿元 | 0.0亿元 | 0.0% |\n\n## 负债总额\n\n| 年份 | 机构报送值 | 外网值 | 差异值 | 差异率 |\n| --- | --- | --- | --- | --- |\n| 2024 | 1374.67亿元 | 1374.87亿元 | 0.2亿元 | 0.000145% |\n| 2023 | 1316.46亿元 | 1316.46亿元 | 0.0亿元 | 0.0% |\n\n## 净利润\n\n| 年份 | 机构报送值 | 外网值 | 差异值 | 差异率 |\n| --- | --- | --- | --- | --- |\n| 2024 | 58.7亿元 | 58.7亿元 | 0.0亿元 | 0.0% |\n| 2023 | 51.67亿元 | 51.67亿元 | 0.0亿元 | 0.0% |\n\n## 营业收入\n\n| 年份 | 机构报送值 | 外网值 | 差异值 | 差异率 |\n| --- | --- | --- | --- | --- |\n| 2024 | 2752.51亿元 | 2752.51亿元 | 0.0亿元 | 0.0% |\n| 2023 | 2602.95亿元 | 2602.95亿元 | 0.0亿元 | 0.0% |\n\n## 税前利润\n\n| 年份 | 机构报送值 | 外网值 | 差异值 | 差异率 |\n| --- | --- | --- | --- | --- |\n| 2024 | 80.2亿元 | 80.2亿元 | 0.0亿元 | 0.0% |\n| 2023 | 70.54亿元 | 70.54亿元 | 0.0亿元 | 0.0% |\n\n## 权益性投资\n\n| 年份 | 机构报送值 | 外网值 | 差异值 | 差异率 |\n| --- | --- | --- | --- | --- |\n| 2024 | 81.11亿元 | 81.11亿元 | 0.0亿元 | 0.0% |\n| 2023 | 84.07亿元 | 84.07亿元 | 0.0亿元 | 0.0% |\n\n## 流动资产\n\n| 年份 | 机构报送值 | 外网值 | 差异值 | 差异率 |\n| --- | --- | --- | --- | --- |\n| 2024 | 1718.23亿元 | 1718.23亿元 | 0.0亿元 | 0.0% |\n| 2023 | 1624.34亿元 | 1624.34亿元 | 0.0亿元 | 0.0% |\n\n## 流动负债\n\n| 年份 | 机构报送值 | 外网值 | 差异值 | 差异率 |\n| --- | --- | --- | --- | --- |\n| 2024 | 1260.38亿元 | 1280.38亿元 | 20.0亿元 | 0.015868% |\n| 2023 | 1223.72亿元 | 1223.74亿元 | 0.02亿元 | 1.6e-05% |\n\n## 实收资本\n\n| 年份 | 机构报送值 | 外网值 | 差异值 | 差异率 |\n| --- | --- | --- | --- | --- |\n| 2024 | 37.08亿元 | None亿元 | N/A | N/A |\n| 2023 | 37.03亿元 | None亿元 | N/A | N/A |\n\n## 现金类资产\n\n| 年份 | 机构报送值 | 外网值 | 差异值 | 差异率 |\n| --- | --- | --- | --- | --- |\n| 2024 | 318.81亿元 | 357.44亿元 | 38.63亿元 | 0.121169% |\n| 2023 | 275.0亿元 | 305.18亿元 | 30.18亿元 | 0.109745% |\n\n## 经营活动现金流\n\n| 年份 | 机构报送值 | 外网值 | 差异值 | 差异率 |\n| --- | --- | --- | --- | --- |\n| 2024 | 58.27亿元 | 58.27亿元 | 0.0亿元 | 0.0% |\n| 2023 | 52.32亿元 | 52.32亿元 | 0.0亿元 | 0.0% |\n\n## 销售商品提供劳务收到的现金\n\n| 年份 | 机构报送值 | 外网值 | 差异值 | 差异率 |\n| --- | --- | --- | --- | --- |\n| 2024 | 3011.38亿元 | None亿元 | N/A | N/A |\n| 2023 | 2836.39亿元 | None亿元 | N/A | N/A |\n\n'}
"""
    print(f"prompt字数：{len(prompt)}")
    async def main():
        # 方式1：单次调用
        # prompt = "请用 JSON 格式返回你的名字和版本。"
        async with LLM(
            think=False, stream=True, print_chunk=True,
            llm_model_name = local_config.llm_model_name_bigger,
            llm_url = local_config.llm_url_bigger
        ) as client:
            llm_res = await client.acall_llm_com(prompt)
            print("\nllm_res:\n", llm_res)
            print(type(llm_res))

        exit()
        # prompt = "今天上海的天气怎么样"
        # async with LLM(think=False, stream=True, print_chunk=True) as client:
        #     llm_res = await client.acall_llm_com(prompt)
        #     print("\nllm_res:\n", llm_res)
        #     print(type(llm_res))




        # 此时 session 已自动关闭

        # # 方式2：多次调用（复用同一个 client）
        # async with LLMClient(think=False, stream=True, print_chunk=True) as client:
        #     res1 = await client.acall_llm_com("今天上海天气如何？")
        #     res2 = await client.acall_llm_com("北京呢？")
        #     print(res1)
        #     print(res2)
        # # 所有调用结束后统一关闭 session

    asyncio.run(main())




    # prompt = "请用 JSON 格式返回你的名字和版本。"
    # llm_res = LLM(think=False, stream=True, print_chunk=True).call_llm_json(prompt)
    # print("\nllm_res:\n", llm_res)
    # print(type(llm_res))

    # prompt = "今天上海的天气怎么样"
    # llm_res = LLM(think=False, stream=True, print_chunk=True).call_llm_com(prompt)
    # print("\nllm_res:\n", llm_res)
    # print(type(llm_res))






    # import asyncio

    # async def main():

    #     prompt = "请用 JSON 格式返回你的名字和版本。"
    #     llm_res = await LLMClient(think=False, stream=True, print_chunk=True).acall_llm_json(prompt)
    #     print("\nllm_res:\n", llm_res)
    #     print(type(llm_res))

    # #     prompt = "今天上海的天气怎么样"
    # #     llm_res = await LLMClient(think=True, stream=True, print_chunk=True).acall_llm_com(prompt)
        
    # #     print("\nllm_res:\n", llm_res)


    #     # 显式关闭 session（程序结束时调用）
    #     await LLMClient.close_async_session()

    # asyncio.run(main())