from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB",
    task="text-generation"
)

model = ChatHuggingFace(llm=llm)

while True:
    user_input = input("You: ")
    if user_input.lower() in ["exit", "quit"]:
        print("Exiting the chat. Goodbye!")
        break

    result = model.invoke(user_input)
    print(f"AI: {result.content}")
