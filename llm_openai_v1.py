# import sys
# from pathlib import Path
# sys.path.append(str(Path(__file__).resolve().parent.parent))
# # print(f"\n添加：{str(Path(__file__).resolve().parent.parent)}\n")
# # exit()

import re
import json
import time
import asyncio
import traceback
from json_repair import repair_json
from openai import AsyncOpenAI
from typing import Optional, Any, Union, Dict, List, Tuple
import base64
import mimetypes


class env_config:

    Limit_Token_Force = 30000
    Think_Budget = 81920
    Rate_Limit_Wait = 60


    ### === LLM ========================================================================================================

    # ### **** Nvidia ****
    # llm_base_url = "https://integrate.api.nvidia.com/v1"
    # llm_api_key = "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"
    # # llm_model_name = "qwen/qwen3-next-80b-a3b-thinking"
    # # llm_model_name = "qwen/qwen3-next-80b-a3b-instruct"
    # # llm_model_name = "qwen/qwen3.5-397b-a17b"
    # # llm_model_name = "nvidia/nemotron-3-super-120b-a12b"
    # # llm_model_name = "google/gemma-4-31b-it"
    # # llm_model_name ="nvidia/nemotron-nano-12b-v2-vl"
    # llm_model_name = "qwen/qwen3.5-122b-a10b"

    ### **** 硅基 ****
    llm_base_url = "https://api.siliconflow.cn/v1/"
    # llm_api_key = "sk-qzploherkdfcyhbdlowbxkvullxlrcmnpgvnyznulpheijje"
    # llm_api_key = "sk-dbzltpcntrepeslxfbthpoeptdrcsxzfrlhcboskrldzovqc"
    llm_api_key = "sk-ffvtabwgxnakjchbfnzxwbxvpfwidjwmwmyvglkrhhsqgefd"
    # llm_model_name = "THUDM/GLM-4.1V-9B-Thinking"
    # llm_model_name = "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B"
    # llm_model_name = "THUDM/GLM-Z1-9B-0414"
    # llm_model_name = "THUDM/GLM-4-9B-0414"
    # llm_model_name = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
    # llm_model_name = "Qwen/Qwen2.5-7B-Instruct"
    llm_model_name = "Qwen/Qwen3-8B"
    # llm_model_name = "Qwen/Qwen3.5-122B-A10B"

    # ### **** Local_Ollama ****
    # llm_api_key = ""
    # llm_base_url = 'http://172.22.244.139:18081/v1'
    # # llm_model_name = "qwen3-vl:32b"       # 5 t/s
    # # llm_model_name = "qwen3-vl:30b"       # 39 t/s
    # # llm_model_name = "qwen3.5:27b"        # 5.82 t/s
    # # llm_model_name = "qwen3.5:35b"        # 13 t/s
    # # llm_model_name = "qwen3.5:9b"         # 84 t/s
    # # llm_model_name = "qwen3-coder:30b"    # 41 t/s
    # # llm_model_name = "qwen3:32b"          # 7 t/s
    # # llm_model_name = "qwen3:30b"          # 待下载
    # # llm_model_name = "qwen3:14b"            # 63 t/s
    # llm_model_name = "qwen3:8b"           # 106 t/s
    # # llm_model_name = "glm-4.7-flash:q4_K_M" # 32.56 tokens/s 33.14 tokens/s
    # # llm_model_name = "gemma4:31b" # 5.91 tokens/s
    # # llm_model_name = "gemma4:26b"   # 27.49 tokens/s 
    # # llm_model_name = "qwen3-next:80b"
    # # llm_model_name = "olmo-3.1:32b"
    # # llm_model_name = "olmo-3:32b"
    # # llm_model_name = "nemotron-3-nano:30b"
    # # llm_model_name = "ministral-3:14b"
    # # llm_model_name = "qwen3-vl:32b"
    # # llm_model_name = "lfm2:24b"
    # # llm_model_name = "gemma4:e4b"
    # # llm_model_name = "deepseek-ocr:latest"
    # # llm_model_name = "qwen2.5vl:3b"
    # # llm_model_name = "deepseek-ocr:3b" # 314.97 tokens/s
    # # llm_model_name = "qwen2.5vl:7b"
    # # llm_model_name = "qwen3-vl:8b"

    # # ### **** Local_vLLM **** 
    # llm_api_key = ""
    # llm_base_url = 'http://172.22.244.139:8090/v1'
    # # llm_model_name = "Qwen3-4B"
    # llm_model_name = "Qwen3-8B-FP8"


    ### === vLLM ========================================================================================================
    # ### **** 硅基 ****
    # vllm_base_url = "https://api.siliconflow.cn/v1/"
    # vllm_api_key = "sk-ffvtabwgxnakjchbfnzxwbxvpfwidjwmwmyvglkrhhsqgefd"
    # vllm_model_name = "Qwen/Qwen3-VL-8B-Instruct"

    # ### **** Nvidia ****
    # vllm_base_url="https://integrate.api.nvidia.com/v1/"
    # vllm_api_key = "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"
    # # vllm_model_name = "qwen/qwen3.5-397b-a17b"
    # # vllm_model_name = "qwen/qwen3.5-122b-a10b"
    # # vllm_model_name = "meta/llama-3.2-90b-vision-instruct" #LJ
    # # vllm_model_name = "meta/llama-3.2-11b-vision-instruct"  #LJ
    # # vllm_model_name = "nvidia/llama-3.1-nemotron-nano-vl-8b-v1" #LJ
    # # vllm_model_name ="nvidia/nemotron-nano-12b-v2-vl"
    # vllm_model_name = "google/gemma-4-31b-it"

    ### **** Local_Ollama ****
    vllm_api_key = ""
    vllm_base_url = 'http://172.22.244.139:18081/v1'
    vllm_model_name = "qwen3-vl:8b"






class LLM_OpenAI:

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

        self.llm_client = AsyncOpenAI(
            base_url=llm_base_url,
            api_key=llm_api_key
        )

        self.vllm_client = AsyncOpenAI(
            base_url=vllm_base_url,
            api_key=vllm_api_key
        )


    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.llm_client.close()
        await self.vllm_client.close()


    @staticmethod
    def generate_prompt(template: str, params: Dict[str, Any]) -> str:
        """生成 prompt"""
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

        if not self.think:
            prompt = "/no_think\n" + prompt

        return prompt


    @staticmethod
    def _img_b64encode(image_path: str) -> str:
        mime, _ = mimetypes.guess_type(image_path)
        if not mime:
            mime = "image/jpeg"
        with open(image_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
        return f"data:{mime};base64,{b64}"


    def _usage_process(self, final_usage, start_time, end_time, first_token_time, print_usage=False):
        
        """
        # final_usage格式-Openai: 
        CompletionUsage(
            completion_tokens=102, 
            prompt_tokens=9, 
            total_tokens=111, 
            completion_tokens_details=CompletionTokensDetails(
                accepted_prediction_tokens=None, 
                audio_tokens=None, 
                reasoning_tokens=78, 
                rejected_prediction_tokens=None
            ), 
            prompt_tokens_details=PromptTokensDetails(
                audio_tokens=None, 
                cached_tokens=0
            ), 
            prompt_cache_hit_tokens=0, 
            prompt_cache_miss_tokens=9
        )
        # final_usage格式-Ollama: 
        CompletionUsage(
            completion_tokens=181, 
            prompt_tokens=11, 
            total_tokens=192, 
            completion_tokens_details=None, 
            prompt_tokens_details=None
        )
        """
        total_time = end_time - start_time   # 总耗时  
        prompt_tokens = getattr(final_usage, 'prompt_tokens', 0)            # 输入Token
        completion_tokens = getattr(final_usage, 'completion_tokens', 0)    # 输出Token
        total_tokens = getattr(final_usage, 'total_tokens', prompt_tokens + completion_tokens) # 总计Token

        # 首 Token 耗时 (TTFT) - (流式:first_token_time-start_time | 非流式:等同于total_time)
        ttft = (first_token_time - start_time) if first_token_time else total_time

        # 生成耗时 - 计算 (流式:生成耗时=总时间-首字节延迟 | 非流式:生成耗时=总时间 )
        gen_time = (end_time - first_token_time) if first_token_time else total_time
        
        # 每秒Token生成数量 (TPS)
        tps = completion_tokens / gen_time if gen_time > 0 else 0

        usage_statistics_dict = {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
                "total_time": round(total_time, 3),
                "ttft": round(ttft, 3),
                "tps": round(tps, 2),
            }
            
        if print_usage:
            print(
                f"\n=== Usage {'==='*9}"
                f"\n输入Token      | {prompt_tokens}"
                f"\n输出Token      | {completion_tokens}"
                f"\n总计Token      | {total_tokens}"
                f"\n总耗时         | {total_time:.3f} s"
                f"\n首字延迟(TTFT) | {ttft:.3f} s"
                f"\n速度(TPS)      | {tps:.2f} tokens/s"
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

        async for chunk in stream:
            
            if hasattr(chunk, 'usage') and chunk.usage:
                final_usage = chunk.usage # 覆盖式收集 usage

            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta

            # 捕获首字时间
            if first_token_time is None:         
                if (getattr(delta, 'reasoning_content', '') or
                    getattr(delta, 'reasoning', '') or
                    getattr(delta, 'content', '')):
                    first_token_time = time.perf_counter()

            #  处理 Reasoning | 处理 Content
            reasoning_chunk = (
                getattr(delta, 'reasoning_content', '') or
                getattr(delta, 'reasoning', '')
            )
            reasoning += reasoning_chunk
            content_chunk = getattr(delta, 'content', "") or ""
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
    )-> Tuple[Union[dict, str], Optional[str], Optional[dict]]:
        """基础调用方法"""

        call_kwargs = {
            "model": model_name,
            "messages": messages,
            "stream": stream,
        }
        if stream: call_kwargs["stream_options"] = {"include_usage": True}
        if return_json: call_kwargs["response_format"] = {"type": "json_object"}
        if response_format: call_kwargs["response_format"] = response_format
        if temperature is not None: call_kwargs["temperature"] = temperature
        if seed is not None: call_kwargs["seed"] = seed
        if think is not None and model_allow_think:
            call_kwargs["extra_body"] = {
                "enable_thinking": think,
                "chat_template_kwargs": {"enable_thinking": think},
            }
            if think_budget is not None: call_kwargs["extra_body"].update({"thinking_budget": think_budget})

        # Call
        for attempt in range(max_retries + 1):
            try:
                start_time = time.perf_counter() # 记录开始时间-使用更精确的单调时钟
                response = await client.chat.completions.create(**call_kwargs)

                if stream:
                    answer, reasoning, usage, first_token_time = await self._process_stream(response, print_chunk=print_chunk)
                else:
                    res_msg = response.choices[0].message
                    answer = res_msg.content.strip() if res_msg.content else ""
                    reasoning = getattr(res_msg, 'reasoning_content', '') or ''
                    usage = getattr(response, 'usage', None)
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

        image_contents = [
            {"type": "image_url", "image_url": {"url": self._img_b64encode(img_path)}}
            for img_path in img_paths
        ]

        messages = [
            {
                "role": "user",
                "content": image_contents + [{"type": "text", "text": prompt}],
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

        async with LLM_OpenAI(think=True, stream=True, print_chunk=True, print_usage=True) as client:
            prompt = "背诵出师表"
            prompt = "你是谁"
            llm_res = await client.acall_llm(prompt)
            print(f"\n=== llm_res {'==='*26}\n{llm_res}\n{'==='*30}")
            print(type(llm_res))
        exit()

        # async with LLM_OpenAI(think=False, stream=True, print_chunk=True, print_usage=True) as client:
        #     prompt = "请用 JSON 格式返回你的名字和版本。"
        #     # prompt = "返回你的名字和版本。"
        #     # prompt = "你好"
        #     llm_res = await client.acall_llm(prompt, return_json=True)
        #     print(f"\n=== llm_res {'==='*26}\n{json.dumps(llm_res, indent=4, ensure_ascii=False)}\n{'==='*30}")
        #     print(type(llm_res))
        # exit()

        # async with LLM_OpenAI(think=False, stream=True, print_chunk=True, print_usage=True) as client:
        #     prompt = "你是谁"
        #     response_format={
        #         "type": "json_schema",
        #         "json_schema": {
        #             "name": "person_info",
        #             "strict": True, # 开启严格模式
        #             "schema": {
        #                 "type": "object",
        #                 "properties": {
        #                     "姓名": {"type": "string"},
        #                     "版本": {"type": "integer"}
        #                 },
        #                 "required": ["姓名", "版本"],
        #                 "additionalProperties": False # 严格模式要求必须设为 False
        #             }
        #         }
        #     }
        #     llm_res = await client.acall_llm(prompt, return_json=True, response_format=response_format)
        #     print(f"\n=== llm_res {'==='*26}\n{json.dumps(llm_res, indent=4, ensure_ascii=False)}\n{'==='*30}")
        #     print(type(llm_res))
        # exit()









        # ### === vLLM_test =========================================================================================
        # async with LLM_OpenAI(think=True, stream=True, print_chunk=True, print_usage=True) as client:
        #     img_paths = ['test_img/t1.png', 'test_img/t2.png']
        #     prompt = "描述图片中的内容"
        #     llm_res = await client.acall_vllm(img_paths, prompt)
        #     print(f"\n=== llm_res {'==='*26}\n{llm_res}\n{'==='*30}")
        #     print(type(llm_res))
        # exit()

        # async with LLM_OpenAI(think=False, stream=True, print_chunk=True, print_usage=True) as client:
        #     img_paths = ['test_img/t1.png']
        #     prompt = """
        #         # 任务
        #         识别验证码结果，并严格按照要求的 JSON 格式输出。
        #         ## 回复格式如下：
        #         {{"fill_str":"string"}}
        #         ## 注意：
        #         你要回复的是填写结果而不是识别结果,
        #         如识别到12-5=？那么应该回复
        #         {{"fill_str":"7"}}
        #     """
        #     llm_res = await client.acall_vllm(img_paths, prompt=textwrap.dedent(prompt).strip(), return_json=True)
        #     print(f"\n=== llm_res {'==='*26}\n{json.dumps(llm_res, indent=4, ensure_ascii=False)}\n{'==='*30}")
            
        #     print(type(llm_res))
        # exit()

        async with LLM_OpenAI(think=True, stream=True, print_chunk=True, print_usage=True) as client:
            img_paths = ['test_img/t1.png']
            prompt = """
                # 任务
                识别验证码的计算结果
            """
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "person_info",
                    "strict": True, # 开启严格模式
                    "schema": {
                        "type": "object",
                        "properties": {
                            "fill_str": {"type": "string"},
                        },
                        "required": ["fill_str"],
                        "additionalProperties": False # 严格模式要求必须设为 False
                    }
                }
            }
            llm_res = await client.acall_vllm(img_paths, prompt=textwrap.dedent(prompt).strip(), return_json=True,response_format=response_format)
            print(f"\n=== llm_res {'==='*26}\n{json.dumps(llm_res, indent=4, ensure_ascii=False)}\n{'==='*30}")
            
            print(type(llm_res))
    


            






        # # # 用法2 - 手动close
        # llm_client = LLM(think=False, stream=True, print_chunk=True)
        # try:
        #     llm_res = await llm_client.acall_llm("你好")
        # finally:
        #     await llm_client.client.close()  # 手动关闭

        # print(f"\n=== llm_res {'==='*26}\n{llm_res}\n{'==='*30}")
        # print(type(llm_res))



    asyncio.run(main())



