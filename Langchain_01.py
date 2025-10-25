"""
===========================================================
🎯 LangChain + Gemini API — Teaching Example
===========================================================
Goal:
-----
To understand how LangChain connects with the Gemini API
and how an LLM (Large Language Model) can be used inside
a Python app with structured workflow.

Concepts Covered:
-----------------
1. Loading environment variables safely (API key)
2. Initializing an LLM model using LangChain
3. Sending a prompt (human question)
4. Getting and displaying the AI's response

Why LangChain?
---------------
LangChain acts as a *bridge* between your app and the AI model.
It standardizes how you talk to different LLMs (OpenAI, Gemini, Claude, etc.)
and makes it easier to:
    - build chatbots
    - connect tools (databases, search, files)
    - add memory
    - chain multiple reasoning steps

-----------------------------------------------------------
"""

# --- 1️⃣ Imports ---
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

def main():
    """
    Main driver function that runs the LangChain + Gemini example.
    """

    # --- 2️⃣ Load Environment Variables ---
    # Load .env file so you don’t hardcode secrets in code.
    # Your .env file must have:
    # GOOGLE_API_KEY="your_api_key_here"
    load_dotenv()

    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        print("❌ Error: GOOGLE_API_KEY not found in .env file.")
        print("💡 Create a .env file and add this line:")
        print('   GOOGLE_API_KEY="your_actual_google_api_key"')
        return

    # --- 3️⃣ Initialize the Model ---
    # ChatGoogleGenerativeAI is LangChain’s wrapper for Gemini chat models.
    # It handles the connection, formatting, and response parsing for you.
    try:
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.0-flash",  
            google_api_key=api_key,
            temperature=0.7            # Controls creativity: 0 (factual) → 1 (creative)
        )
    except Exception as e:
        print(f"⚠️ Error initializing Gemini model: {e}")
        return

    # --- 4️⃣ Define a Prompt ---
    # A simple, natural-language question.
    # The model doesn’t need a special format — just a human-like query.
    prompt_text = "What are the key benefits of using LangChain with Gemini API?"

    print("\n💬 Sending prompt to Gemini:")
    print(f"» {prompt_text}")

    # --- 5️⃣ Invoke the Model ---
    # The `.invoke()` method is how we “call” the model.
    # It sends the text → Gemini API → returns structured response.
    try:
        response = llm.invoke(prompt_text)

        # --- 6️⃣ Display Output ---
        print("\n🤖 --- Model Response ---")
        print(response.content)
        print("--------------------------")

    except Exception as e:
        print(f"❌ An error occurred while invoking the model: {e}")

# --- 7️⃣ Run the Script ---
if __name__ == "__main__":
    """
    Run this script in your terminal with:
        python langchain_gemini_demo.py

    Make sure you have installed the libraries:
        pip install python-dotenv langchain langchain_google_genai

    and your .env file is in the same directory.
    """
    main()
