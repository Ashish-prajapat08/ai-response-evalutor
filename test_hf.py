import os
import requests
API_URL = "https://router.huggingface.co/v1/chat/completions"
headers = {"Authorization": f"Bearer {os.environ.get('HF_API_TOKEN')}"}
response = requests.post(API_URL, headers=headers, json={
    "model": "Qwen/Qwen2.5-0.5B-Instruct:featherless-ai",
    "messages": [{"role": "user", "content": "Say hello world"}]
})
print(response.status_code)
print(response.text)
