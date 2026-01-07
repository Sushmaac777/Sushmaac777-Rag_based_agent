from agent import RAGAgent
import sys

def interactive_chat():
    print("------------------------------------------")
    print("   HR RAG AGENT: INTERACTIVE CHAT   ")
    print("------------------------------------------")
    print("Type your questions below.")
    print("Type 'exit' or 'quit' to stop.\n")

    try:
        agent = RAGAgent()
    except Exception as e:
        print(f" Error initializing agent: {e}")
        return

    while True:
        try:
            user_input = input("\n👤 You: ").strip()
            
            if not user_input:
                continue
                
            if user_input.lower() in ['exit', 'quit']:
                print("\nGoodbye! 👋")
                break

            print("\n🤖 Thinking...")
            answer = agent.ask(user_input)
            print(f"\n🤖 Agent: {answer}")
            print("-" * 40)

        except KeyboardInterrupt:
            print("\n\nGoodbye! 👋")
            break
        except Exception as e:
            print(f"\n An error occurred: {e}")

if __name__ == "__main__":
    interactive_chat()
