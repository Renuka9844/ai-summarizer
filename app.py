
import streamlit as st
from google import genai

st.set_page_config(
    page_title="AI Text Summarizer",
    page_icon="📝"
)

st.title("📝 AI Text Summarizer")
st.write("Paste your text below and let AI summarize it.")

text = st.text_area("Enter your text here:", height=250)

if st.button("Summarize"):
    if text.strip():

        with st.spinner("Generating summary..."):
            try:
                client = genai.Client(
                    api_key=st.secrets["GEMINI_API_KEY"]
                )

                response = client.models.generate_content(
                    model="gemini-3.8-flash",
                    contents=f"Summarize this text in simple words:\n\n{text}"
                )

                summary = response.text

                st.subheader("Your Summary")
                st.write(summary)

            except Exception as e:
                st.error(f"Something went wrong: {e}")

    else:
        st.warning("Please enter some text first.")
