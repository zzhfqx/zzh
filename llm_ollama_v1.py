# import sys
# from pathlib import Path
# sys.path.append(str(Path(__file__).resolve().parent.parent))
# # print(f"\n添加：{str(Path(__file__).resolve().parent.parent)}\n")
# # exit()

import re
import json
import time
import traceback
from json_repair import repair_json
from ollama import AsyncClient
from typing import Optional, Any, Union, Dict, List, Tuple
import base64
import mimetypes
import asyncio


class env_config:
    Limit_Token_Force = 30000
    Think_Budget = 81920
    Rate_Limit_Wait = 60

    ### === LLM ========================================================================================================
    llm_api_key = ""
    llm_base_url = 'http://172.22.244.139:18081'

    llm_model_name = "qwen3:8b"             # 106 t/s
    # llm_model_name = "qwen3:14b"          # 63 t/s
    # llm_model_name = "qwen3:30b"          # 34 t/s

    # llm_model_name = "qwen2.5vl:7b"           # 116 t/s
    # llm_model_name = "qwen3.5:9b"             # 84 t/s
    # llm_model_name = "qwen3-vl:8b"            # 109 t/s
    # llm_model_name = "qwen3-vl:30b"           # 39 t/s
    
    # llm_model_name = "qwen3-coder:30b"    # 41 t/s
    # llm_model_name = "glm-4.7-flash:q4_K_M"   # 33 t/s
    # llm_model_name = "gemma4:26b"               # 28 t/s 
    # llm_model_name = "nemotron-3-nano:30b"    # 23 t/s
    # llm_model_name = "ministral-3:14b"        # 67 t/s
    # llm_model_name = "lfm2:24b"                 # 127 t/s
    # llm_model_name = "deepseek-ocr:3b"        # 315 t/s

    


    ### === vLLM ========================================================================================================
    vllm_api_key = ""
    vllm_base_url = 'http://172.22.244.139:18081'
    # vllm_model_name = "qwen2.5vl:7b"           # 116 t/s
    vllm_model_name = "qwen3-vl:8b"            # 109 t/s
    # vllm_model_name = "qwen3.5:9b"             # 84 t/s
    # vllm_model_name = "qwen3-vl:30b"           # 39 t/s
    # vllm_model_name = "gemma4:26b"            # 28 t/s 
    # vllm_model_name = "ministral-3:14b"        # 67 t/s 
    # vllm_model_name = "deepseek-ocr:3b"        # 315 t/s
    


class LLM_Ollama:

    def __init__(self,
        think: bool = None,
        stream: bool = False,
        print_chunk: bool = True,
        print_usage: bool = False,
        llm_base_url: str = env_config.llm_base_url,
        llm_api_key: str = env_config.llm_api_key,
        llm_model_name: str = env_config.llm_model_name,
        vllm_base_url: str = env_config.vllm_base_url,
        vllm_api_key: str = env_config.vllm_api_key,
        vllm_model_name: str = env_config.vllm_model_name,
        model_allow_think: bool = True,
    ):
        self.think = think
        self.stream = stream
        self.print_chunk = print_chunk
        self.print_usage = print_usage
        self.model_allow_think = model_allow_think

        self.Limit_Token_Force = env_config.Limit_Token_Force
        self.Rate_Limit_Wait = env_config.Rate_Limit_Wait
        self.Think_Budget = env_config.Think_Budget

        self.llm_model_name = llm_model_name
        self.vllm_model_name = vllm_model_name

        self.llm_client = AsyncClient(host=llm_base_url)
        self.vllm_client = AsyncClient(host=vllm_base_url)

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        pass


    @staticmethod
    def generate_prompt(template: str, params: Dict[str, Any]) -> str:
        try:
            return template.format(**params)
        except KeyError as e:
            raise KeyError(f"模板中使用的变量未提供: {e}")
        except Exception as e:
            raise Exception(f"生成 prompt 时出错: {e}")


    def _process_prompt(self, prompt: str) -> str:
        if len(prompt) > self.Limit_Token_Force:
            print(f"{'---'*20}\n！！！提示词超过阈值{self.Limit_Token_Force}，已截断\n{'---'*20}")
            prompt = prompt[:self.Limit_Token_Force]

        # if not self.think:
        #     prompt = "/no_think\n" + prompt

        return prompt


    @staticmethod
    def _img_b64encode(image_path: str) -> str:
        mime, _ = mimetypes.guess_type(image_path)
        if not mime:
            mime = "image/jpeg"
        with open(image_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
        return b64


    def _usage_process(self, final_usage, start_time, end_time, first_token_time, print_usage=False):
        """
        final_usage = {
            'total_duration': 11244163513, 
            'load_duration': 9469719446, 
            'prompt_eval_count': 11, 
            'prompt_eval_duration': 225726329, 
            'eval_count': 157, 
            'eval_duration': 1081965762
        }
        """

        # 输入Token数
        prompt_tokens = final_usage.get('prompt_eval_count', 0) if final_usage else 0
        # 输出Token数
        completion_tokens = final_usage.get('eval_count', 0) if final_usage else 0
        # 总计Token
        total_tokens = prompt_tokens + completion_tokens
        # 总耗时-init
        total_time_init =  final_usage.get('total_duration') / 1e9
        # 生成耗时-init
        gen_time_init = final_usage.get('eval_duration') / 1e9
        # 总耗时-计算
        # total_time = end_time - start_time
        # # 生成耗时-计算  (流式:生成耗时=总时间-首字节延迟 | 非流式:生成耗时=总时间 )
        # gen_time = (end_time - first_token_time) if first_token_time else total_time
        
        # 首 Token 耗时 (TTFT) - (流式:first_token_time-start_time | 非流式:等同于total_time)
        ttft = (first_token_time - start_time) if first_token_time else total_time_init

        # 每秒Token生成数量 (TPS)
        # tps = completion_tokens / gen_time if gen_time > 0 else 0 # 使用计算
        tps_init = completion_tokens / gen_time_init if gen_time_init > 0 else 0 # 使用init
        
        usage_statistics_dict = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "total_time": round(total_time_init, 3),
            "ttft": round(ttft, 3),
            "tps": round(tps_init, 2),
        }

        if print_usage:
            print(
                f"\n=== Usage {'==='*9}"
                f"\n输入Token      | {prompt_tokens}"
                f"\n输出Token      | {completion_tokens}"
                f"\n总计Token      | {total_tokens}"
                f"\n总请求耗时     | {total_time_init:.3f} s"
                f"\n首字延迟(TTFT) | {ttft:.3f} s"
                f"\n速度(TPS)      | {tps_init:.2f} tokens/s"
                f"\n{'==='*13}"
            )

        return usage_statistics_dict


    async def _process_stream(self, stream, print_chunk=True):
        """处理流式响应"""
        answer = ""
        reasoning = ""
        first_token_time = None
        final_usage = None
        has_started_reasoning = False
        has_ended_reasoning = False

        async for part in stream:

            if hasattr(part, 'done') and part.done:
                final_usage = {
                    'total_duration': getattr(part, 'total_duration', 0),               # 总耗时
                    'load_duration':getattr(part, 'load_duration', 0),                  # 加载模型耗时
                    'prompt_eval_count': getattr(part, 'prompt_eval_count', 0),         # 输入Token数
                    'prompt_eval_duration': getattr(part, 'prompt_eval_duration', 0),   # 处理输入耗时
                    'eval_count': getattr(part, 'eval_count', 0),                       # 输出Token数
                    'eval_duration': getattr(part, 'eval_duration', 0),                 # 生成耗时
                }

            if not hasattr(part, 'message'):
                continue

            msg = part.message
            # print(msg)
            # print()
            
            # 捕获首字时间
            if first_token_time is None:
                if (getattr(msg, 'thinking', '') or getattr(msg, 'content', '')):
                    first_token_time = time.perf_counter()

            #  处理 Reasoning | 处理 Content
            reasoning_chunk = getattr(msg, 'thinking', '') or ''
            reasoning += reasoning_chunk
            content_chunk = getattr(msg, 'content', '') or ''
            answer += content_chunk

            if print_chunk:
                if reasoning_chunk and not has_started_reasoning:
                    print("<think>", flush=True)
                    has_started_reasoning = True
                if content_chunk and has_started_reasoning and not has_ended_reasoning:
                    print("</think>", flush=True)
                    has_ended_reasoning = True

                print(reasoning_chunk or content_chunk, end='', flush=True)

        if print_chunk: print()

        return answer, reasoning, final_usage, first_token_time



    async def acall_base(self,
        client,
        model_name: str,
        messages: List[Dict],
        think: bool=None, 
        stream: bool=False,
        print_chunk: bool = True,
        print_usage: bool = False,
        return_json: bool = False,
        max_retries: int = 10,
        retry_delay: int = 1,
        bak_res: Optional[dict] = None,
        handle_rate_limit: bool = True,
        seed: Optional[int] = None,
        temperature: Optional[float] = None,
        response_format: Optional[dict] = None,
        model_allow_think: bool = True,
        think_budget: int = None,
        Rate_Limit_Wait = 60
    ) -> Tuple[Union[dict, str], Optional[str], Optional[dict]]:
        """基础调用方法"""

        call_kwargs = {
            "model": model_name,
            "messages": messages,
            "stream": stream,
        }
        options = {}
        if return_json: call_kwargs["format"] = "json"
        if response_format: call_kwargs["format"] = response_format

        if think is not None and model_allow_think:
            call_kwargs["think"] = think
            if think_budget is not None: options["think_budget"] = think_budget
        if temperature is not None: options["temperature"] = temperature
        if seed is not None: options["seed"] = seed
        if options: call_kwargs["options"] = options

        for attempt in range(max_retries + 1):
            try:
                start_time = time.perf_counter() # 记录开始时间-使用更精确的单调时钟
                response = await client.chat(**call_kwargs)

                if stream:
                    answer, reasoning, usage, first_token_time = await self._process_stream(response, print_chunk=print_chunk)
                else:
                    message = getattr(response, "message", None)
                    answer = getattr(message, "content", "") if message else ""
                    reasoning = getattr(message, "thinking", "") if message else ""
                    usage = {
                        'total_duration': getattr(response, 'total_duration', 0),               # 总耗时
                        'load_duration':getattr(response, 'load_duration', 0),                  # 加载模型耗时
                        'prompt_eval_count': getattr(response, 'prompt_eval_count', 0),         # 输入Token数
                        'prompt_eval_duration': getattr(response, 'prompt_eval_duration', 0),   # 处理输入耗时
                        'eval_count': getattr(response, 'eval_count', 0),                       # 输出Token数
                        'eval_duration': getattr(response, 'eval_duration', 0),                 # 生成耗时
                    }
                    first_token_time = None # 非流式不计算 TTFT

                end_time = time.perf_counter()  # 记录结束时间

                # usage统计
                usage_statistics_dict = self._usage_process(usage, start_time, end_time, first_token_time, print_usage=print_usage) if usage else {}

                # answer处理
                # answer = re.sub(r'<think>.*?</think>', '', answer, flags=re.DOTALL).strip() # 去除<think>和</think>之间的文字
                answer = re.sub(r'(?s).*</think>', '', answer).strip() # 提取</think>之后的文字

                if return_json:
                    answer = repair_json(answer, return_objects=True)

                return answer, reasoning, usage_statistics_dict
            except Exception as e:
                error_str = "".join(traceback.format_exception_only(type(e), e)).strip()
                msg = f"[Error] LLM call failed (attempt {attempt + 1}): {error_str}"
                print(msg)

                if attempt >= max_retries:
                    print("已达到最大重试次数，调用最终失败。")
                    if return_json:
                        answer = {} if bak_res is None else bak_res
                    else:
                        answer = msg
                    return answer, "", {}

                # 准备重试
                if handle_rate_limit and ("429" in error_str or "rate limit" in error_str.lower()):
                    print(f"触发限流, 等待{Rate_Limit_Wait}秒后重试...")
                    await asyncio.sleep(Rate_Limit_Wait)
                else:
                    await asyncio.sleep(retry_delay)



    async def acall_llm(self,
        prompt: str,
        return_json: bool = False,
        max_retries: int = 10,
        retry_delay: int = 1,
        bak_res: Optional[dict] = None,
        handle_rate_limit: bool = True,
        seed: Optional[int] = None,
        temperature: Optional[float] = None,
        response_format: Optional[dict] = None,
        think_budget: int = None,
        Rate_Limit_Wait = 60
    )-> Union[dict, str]:
        """调用文本 LLM"""

        prompt = self._process_prompt(prompt)

        messages = [
            {"role": "user", "content": prompt}
        ]

        answer, reasoning, usage_statistics_dict = await self.acall_base(
            client=self.llm_client,
            model_name=self.llm_model_name,
            messages=messages,
            think=self.think,
            stream=self.stream,
            print_chunk=self.print_chunk,
            print_usage=self.print_usage,
            return_json=return_json,
            max_retries=max_retries,
            retry_delay=retry_delay,
            bak_res=bak_res,
            handle_rate_limit=handle_rate_limit,
            seed=seed,
            temperature=temperature,
            response_format=response_format,
            model_allow_think=self.model_allow_think,
            think_budget=think_budget,
            Rate_Limit_Wait=Rate_Limit_Wait
        )

        return answer



    async def acall_vllm(self, 
        img_paths: List[str],
        prompt: str,
        return_json: bool = False,
        max_retries: int = 10,
        retry_delay: int = 1,
        bak_res: Optional[dict] = None,
        handle_rate_limit: bool = True,
        seed: Optional[int] = None,
        temperature: Optional[float] = None,
        response_format: Optional[dict] = None,
        think_budget: int = None,
        Rate_Limit_Wait = 60
    )-> Union[dict, str]:
        """调用视觉 LLM"""

        prompt = self._process_prompt(prompt)

        messages = [
            {
                "role": "user",
                "content": prompt,
                "images": [self._img_b64encode(img_path) for img_path in img_paths]
            }
        ]

        answer, reasoning, usage_statistics_dict = await self.acall_base(
            client=self.vllm_client,
            model_name=self.vllm_model_name,
            messages=messages,
            think=self.think,
            stream=self.stream,
            print_chunk=self.print_chunk,
            print_usage=self.print_usage,
            return_json=return_json,
            max_retries=max_retries,
            retry_delay=retry_delay,
            bak_res=bak_res,
            handle_rate_limit=handle_rate_limit,
            seed=seed,
            temperature=temperature,
            response_format=response_format,
            model_allow_think=self.model_allow_think,
            think_budget=think_budget,
            Rate_Limit_Wait=Rate_Limit_Wait
        )


        return answer




if __name__ == "__main__":
    import asyncio
    import json
    import textwrap


    async def main():


        ### === LLM_test =========================================================================================

        async with LLM_Ollama(think=True, stream=True, print_chunk=True, print_usage=True) as client:
            prompt = "你好"
            llm_res = await client.acall_llm(prompt, seed=123, temperature=1)
            print(f"\n=== llm_res {'==='*26}\n{llm_res}\n{'==='*30}")
            print(type(llm_res))
        exit()

        # async with LLM_Ollama(think=False, stream=True, print_chunk=True, print_usage=True) as client:
        #     prompt = "请用 JSON 格式返回你的名字和版本。"
        #     # prompt = "返回你的名字和版本。"
        #     prompt = "你好"
        #     llm_res = await client.acall_llm(prompt, return_json=True)
        #     print(f"\n=== llm_res {'==='*26}\n{json.dumps(llm_res, indent=4, ensure_ascii=False)}\n{'==='*30}")
        #     print(type(llm_res))
        # exit()

        # async with LLM_Ollama(think=False, stream=True, print_chunk=True, print_usage=True) as client:
        #     # prompt = "请用 JSON 格式返回你的名字和版本。"
        #     # prompt = "返回你的名字和版本。"
        #     prompt = "你是谁"
        #     response_format = {
        #         "type": "object",
        #         "properties": {
        #             "姓名": {
        #                 "type": "string"
        #             },
        #             "版本": {
        #                 "type": "string"
        #             }
        #         },
        #         "required": [
        #             "姓名",
        #             "版本"
        #         ]
        #     }
        #     llm_res = await client.acall_llm(prompt, return_json=True, response_format=response_format)
        #     print(f"\n=== llm_res {'==='*26}\n{json.dumps(llm_res, indent=4, ensure_ascii=False)}\n{'==='*30}")
        #     print(type(llm_res))

        # exit()


        # ### === vLLM_test =========================================================================================
        # async with LLM_Ollama(think=False, stream=True, print_chunk=True, print_usage=True, model_allow_think=False) as client:
        #     img_paths = ['test_img/t1.png', 'test_img/t2.png']
        #     prompt = "markerdown"
        #     prompt = "html"
        #     prompt = "md"
        #     prompt = "ocr"
        #     prompt = ""
        #     prompt = "描述图片中的内容"
        #     llm_res = await client.acall_vllm(img_paths, prompt)
        #     print(f"\n=== llm_res {'==='*26}\n{llm_res}\n{'==='*30}")
        #     print(type(llm_res))
        # exit()

        async with LLM_Ollama(think=True, stream=True, print_chunk=True, print_usage=True) as client:
            img_paths = ['test_img/t1.png']
            # prompt = """
            #     # 任务
            #     识别验证码的计算结果，并严格按照要求的 JSON 格式输出。
            #     ## 回复格式如下：
            #     {{"fill_str":"string"}}
            #     ## 注意：
            #     你要回复的是填写结果而不是识别结果,
            #     如识别到12-5=？那么应该回复
            #     {{"fill_str":"7"}}
            # """
            prompt = """
            # Task
Identify the mathematical expression in the CAPTCHA image, calculate the result, and output the answer strictly in the required JSON format.

## Output Format:
{"fill_str": "string"}

## Important Rules:
1. Your response must be the final calculated result, NOT the transcribed expression.
2. Example: If the CAPTCHA shows "12-5=?", your response should be:
   {"fill_str": "7"}
3. Provide ONLY the JSON object. Do not include any conversational text or explanations.
            """
            llm_res = await client.acall_vllm(img_paths, prompt=textwrap.dedent(prompt).strip(), return_json=True)
            print(f"\n=== llm_res {'==='*26}\n{json.dumps(llm_res, indent=4, ensure_ascii=False)}\n{'==='*30}")
            print(type(llm_res))
            exit()


            
        # async with LLM_Ollama(think=True, stream=True, print_chunk=True, print_usage=True, model_allow_think=False) as client:
        #     img_paths = ['test_img/t1.png']
        #     prompt = """
        #         # 任务
        #         识别验证码的计算结果
        #     """
        #     response_format = {
        #         "type": "object",
        #         "properties": {
        #             "fill_str": {"type": "string"},
        #         },
        #         "required": ["fill_str"]
        #     }
        #     llm_res = await client.acall_vllm(img_paths, prompt=textwrap.dedent(prompt).strip(), return_json=True, response_format=response_format)
        #     print(f"\n=== llm_res {'==='*26}\n{json.dumps(llm_res, indent=4, ensure_ascii=False)}\n{'==='*30}")
        #     print(type(llm_res))
    









        # # # 用法2 - 手动close
        # llm_client = LLM(think=False, stream=True, print_chunk=True)
        # try:
        #     llm_res = await llm_client.acall_llm("你好")
        # finally:
        #     pass

        # print(f"\n=== llm_res {'==='*26}\n{llm_res}\n{'==='*30}")
        # print(type(llm_res))



    asyncio.run(main())

