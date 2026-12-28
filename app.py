
import streamlit as st
from google import genai

# Page configuration
st.set_page_config(
    page_title="AI Text Summarizer"
)

# Page title
st.title("AI Text Summarizer")
st.write("Paste your text below and let AI summarize it.")

# Text input
text = st.text_area(
    "Enter your text here:",
    height=250
)

# Summarize button
if st.button("Summarize"):

    if text.strip():

        with st.spinner("Generating summary..."):

            try:
                # Connect to Gemini
                client = genai.Client(
                    api_key=st.secrets["GEMINI_API_KEY"]
                )

                # Display summary heading
                st.subheader("Your Summary")

                # Create a placeholder for streaming output
                summary_placeholder = st.empty()
                summary = ""

                # Generate summary gradually
                for chunk in client.models.generate_content_stream(
                    model="gemini-3.5-flash-lite",
                    contents=f"Summarize this text in simple words:\n\n{text}"
                ):

                    if chunk.text:
                        summary += chunk.text
                        summary_placeholder.write(summary)

                if not summary:
                    st.warning("No summary was generated. Please try again.")

            except Exception as e:
                st.error(f"Something went wrong: {e}")

    else:
        st.warning("Please enter some text first.")
