
import streamlit as st
import requests

st.set_page_config(page_title="AI Text Summarizer")

st.title("AI Text Summarizer")
st.write("Paste your text below and let AI summarize it.")

text = st.text_area("Enter your text here:", height=250)

if st.button("Summarize"):
    if text.strip():
        with st.spinner("Generating summary..."):
            try:
                response = requests.post(
                    "http://localhost:11434/api/generate",
                    json={
                        "model": "gemma3:1b",
                        "prompt": f"Summarize this text in simple words:\n\n{text}",
                        "stream": False
                    },
                    timeout=180
                )

                response.raise_for_status()
                summary = response.json()["response"]

                st.subheader("Your Summary")
                st.write(summary)

            except requests.exceptions.RequestException as e:
                st.error(f"Could not connect to Ollama: {e}")

    else:
        st.warning("Please enter some text first.")
