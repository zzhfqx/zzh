


from llm_ollama_v1 import LLM_Ollama
from llm_openai_v1 import LLM_OpenAI
import json
import time



async def call_ollama(prompt):

    async with LLM_Ollama(think=False, stream=True, print_chunk=True, print_usage=True) as client:
        llm_res = await client.acall_llm(prompt)
        # print(f"\n=== llm_res {'==='*26}\n{llm_res}\n{'==='*30}")
        # print(type(llm_res))
        return llm_res



async def call_openai(prompt):

    async with LLM_OpenAI(think=False, stream=True, print_chunk=True, print_usage=True) as client:
        llm_res, _, usage = await client.acall_llm(prompt)

        # print(f"\n=== llm_res {'==='*26}\n{llm_res}\n{'==='*30}")
        # print(type(llm_res))
        return usage



if __name__ == "__main__":
    import asyncio
    import json
    import textwrap



    async def main():

        
        # results = await asyncio.gather(
        #     call_ollama("你是谁"),
        #     call_openai("你是谁")
        # )
                

        # # Ollama并发执行
        # t1 = time.time()
        # results = await asyncio.gather(
        #     call_ollama("你是谁"),
        #     call_ollama("你是谁"),
        #     call_ollama("你是谁"),
        #     call_ollama("你是谁"),
        #     call_ollama("你是谁"),
        #     call_ollama("你是谁"),
        #     call_ollama("你是谁"),
        #     # call_ollama("你是谁"),
        #     # call_ollama("你是谁"),
        #     # call_ollama("你是谁")
        # )
        num = 192*2
        all_usage_list = []
        all_haoshi_list = []
        for i in range(10):
            # OpenAI并发执行
            t1 = time.time()
            usage_list = await asyncio.gather(
                *[call_openai("你好") for _ in range(num)]
            )
            zong_haoshi = round(time.time()-t1, 2)
            all_usage_list.extend(usage_list)
            all_haoshi_list.append(zong_haoshi)
        
        text = str(all_usage_list) + str(all_haoshi_list)
        with open("./res.txt", "w", encoding="utf-8") as f:
            f.write(text)


        # print(f"并发耗时：{time.time()-t1:.2f}秒")
        # print(json.dumps(usage_list, indent=4, ensure_ascii=False))
        # print(f"结果数: {len(usage_list)}")


        import statistics

        fields = ["prompt_tokens", "completion_tokens", "total_tokens", "total_time", "ttft", "tps"]

        usage_averages = {}

        for field in fields:
            values = [item[field] for item in all_usage_list if field in item]
            usage_averages[field] = round(statistics.mean(values), 2) if values else 0

        # 统计总耗时（all_haoshi_list）的平均值
        avg_total_haoshi = round(statistics.mean(all_haoshi_list), 2) if all_haoshi_list else 0

        # 打印结果
        print("=== Usage 指标平均值 ===")
        for k, v in usage_averages.items():
            print(f"{k}: {v}")

        print("\n=== 其他统计 ===")
        print(f"平均每轮（{num}个并发）总耗时: {avg_total_haoshi} 秒")

        return usage_list
            
    

    asyncio.run(main())





