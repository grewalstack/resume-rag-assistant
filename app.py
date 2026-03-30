import streamlit as st
from utils import extract_text_from_pdf, split_text
from rag_pipeline import create_vector_store, retrieve, generate_answer

st.title("Resume + Interview AI Assistant")

st.session_state.setdefault("resume_ready", False)

uploaded_file = st.file_uploader("Upload your resume (PDF)", type=["pdf"])

if uploaded_file:
    text = extract_text_from_pdf(uploaded_file)
    chunks = split_text(text)

    try:
        create_vector_store(chunks)
        st.session_state["resume_ready"] = True
        st.success("Resume processed successfully!")
    except Exception as e:
        st.session_state["resume_ready"] = False
        st.error(f"Failed to process resume: {e}")

question = st.text_input("Ask interview questions:")

if st.button("Generate Answer"):
    if question:
        if not st.session_state.get("resume_ready", False):
            st.error("Please upload a resume (PDF) first.")
        else:
            try:
                context = retrieve(question)
                answer = generate_answer(context, question)

                st.subheader("Answer:")
                st.write(answer)
            except Exception as e:
                st.error(f"Failed to generate answer: {e}")