from backend.app.graph import build_graph

def main():
    app = build_graph()

    print("LangGraph Analytics Chatbot")
    print("Type your analytical questions below.")
    print("Type 'exit' to stop.\n")

    while True:
        question = input("Ask a question: ")

        if question.lower() == "exit":
            print("Stopping chatbot.")
            break

        app.invoke({
            "question": question
        })

        print("✔ Question processed and logged\n")

if __name__ == "__main__":
    main()
