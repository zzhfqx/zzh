


import asyncio
from ollama import AsyncClient
import base64
import mimetypes

def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')


def _img_b64encode(image_path: str, backend="openai") -> str:
    mime, _ = mimetypes.guess_type(image_path)
    if not mime:
        mime = "image/jpeg"
    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    return  b64


async def main():

    llm_base_url = 'http://172.22.244.139:18081'
    llm_model_name = "deepseek-ocr:3b"    
    image_path = "test_img/清平调·其一.png"

    # prompt = "<|grounding|>Given the layout of the image."
    # prompt = "nFree OCR."
    # prompt = "Parse the figure."
    prompt = "<|grounding|>Convert the document to markdown."
    # prompt = "Extract the text in the image."

    respose = await AsyncClient(host=llm_base_url).generate(
        model = llm_model_name,
        prompt = prompt,
        images = [encode_image(image_path)],
        stream = False
    )
    llm_res = respose.response
    print(f"\n=== llm_res {'==='*26}\n{llm_res}\n{'==='*30}")



from llm_ollama_v1 import LLM_Ollama

async def main2():

    llm_base_url = 'http://172.22.244.139:18081'
    llm_model_name = "deepseek-ocr:3b"    
    image_path = "test_img/清平调·其一.png"

    # prompt = "<|grounding|>Given the layout of the image."
    # prompt = "nFree OCR."
    # prompt = "Parse the figure."
    # prompt = "<|grounding|>Convert the document to markdown."
    prompt = "Extract the text in the image."


    messages = [
        {
            "role": "user",
            "content": prompt,
            "images": [_img_b64encode(image_path)]
        }
    ]
    
    call_kwargs = {
        "model": llm_model_name,
        "messages": messages,
        "stream": True
    }

    respose = await AsyncClient(host=llm_base_url).chat(**call_kwargs)
    await LLM_Ollama()._process_stream(stream=respose)

    # llm_res = respose.response
    # print(f"\n=== llm_res {'==='*26}\n{llm_res}\n{'==='*30}")
    



if __name__ == "__main__":
    asyncio.run(main2())

