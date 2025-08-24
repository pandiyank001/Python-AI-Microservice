import os
import openai
from dotenv import load_dotenv

load_dotenv()

# Configure Azure OpenAI
openai.api_type = "azure"
openai.api_key = os.getenv("AZURE_OPENAI_API_KEY")
openai.api_base = os.getenv("AZURE_OPENAI_ENDPOINT")
openai.api_version = os.getenv("AZURE_OPENAI_API_VERSION")

engine = os.getenv("AZURE_OPENAI_ENGINE")

print(f"Testing Azure OpenAI connection...")
print(f"Endpoint: {openai.api_base}")
print(f"API Version: {openai.api_version}")
print(f"Engine/Model: {engine}")

try:
    response = openai.ChatCompletion.create(
        model=engine,
        messages=[
            {"role": "user", "content": "Hello! Please respond with just 'Connection successful!'"}
        ],
        max_tokens=10,
        temperature=0.0
    )
    
    print("✅ Azure OpenAI connection successful!")
    print(f"Response: {response.choices[0].message.content}")
    
except Exception as e:
    print(f"❌ Azure OpenAI connection failed: {e}")
    print("\nTroubleshooting:")
    print("1. Check your API key is correct")
    print("2. Verify your endpoint URL")
    print("3. Make sure your Azure OpenAI resource is deployed")
    print("4. Check if gpt-4o is available in your region")