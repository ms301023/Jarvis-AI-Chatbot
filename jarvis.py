from transformers import pipeline

def main():
    # Load model
    pipe = pipeline(
        "text-generation",
        model="gpt2",
        max_new_tokens=80,
        temperature=0.7,
        do_sample=True,
        pad_token_id=50256
    )

    chat_history = ""

    print("JARVIS is ready. Type 'exit' to quit.\n")

    while True:
        user_input = input("You: ")

        if user_input.lower() == "exit":
            print("JARVIS: Goodbye!")
            break

        prompt = f"""
You are JARVIS, an intelligent AI assistant.
Answer clearly and concisely.

{chat_history}
User: {user_input}
Jarvis:
"""

        generated = pipe(prompt)[0]["generated_text"]
        reply = generated.replace(prompt, "").strip().split("\n")[0]

        print("JARVIS:", reply)

        chat_history += f"\nUser: {user_input}\nJarvis: {reply}"


if __name__ == "__main__":
    main()
