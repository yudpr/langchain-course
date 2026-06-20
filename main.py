from dotenv import load_dotenv
from importlib.metadata import version

load_dotenv()


core_version = version("langchain_core")
lg_version = version("langgraph")
from langchain_openai import ChatOpenAI
from langchain_deepseek import ChatDeepSeek

print(f"langchain-core version: {core_version}")
print(f"langgraph version: {lg_version}")


def main():
    llm_openai = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    response_openai = llm_openai.invoke("Say 'setup complete' in one word")
    print(f"Response from ChatOpenAI: {response_openai}")

    llm_deepseek = ChatDeepSeek(model="deepseek-v4-flash", temperature=0)
    response_deepseek = llm_deepseek.invoke("Say 'setup complete' in one word")
    print(f"Response from ChatDeepSeek: {response_deepseek}")

    print("Setup complete!")
    
if __name__ == "__main__":
    main()
