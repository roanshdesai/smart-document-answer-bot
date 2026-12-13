import tempfile
import os

import streamlit as st

from rag import generate_answer, process_documents


# Set page configuration
st.set_page_config(
    page_title="Smart Document Answer Bot",
    page_icon="📄",
    layout="centered"
)


# App Title
st.title("📄 Your Smart Document Answer Bot")
st.markdown(
    "Ask questions based on content from uploaded PDF, DOCX, or TXT files."
)


# Sidebar - Document Upload
st.sidebar.header("📥 Upload Documents to Process")

uploaded_files = st.sidebar.file_uploader(
    "Choose PDF, DOCX, or TXT files",
    type=["pdf", "docx", "txt"],
    accept_multiple_files=True
)


# Placeholder for status messages
status_placeholder = st.empty()


# Process Documents
if st.sidebar.button("🚀 Process Documents"):

    if not uploaded_files:
        status_placeholder.error(
            "⚠️ Please upload at least one PDF, DOCX, or TXT file."
        )

    else:
        tmp_dir = tempfile.mkdtemp()
        tmp_paths = []

        try:
            # Save uploaded files to temporary directory
            for uploaded_file in uploaded_files:

                tmp_file_path = os.path.join(
                    tmp_dir,
                    os.path.basename(uploaded_file.name)
                )

                with open(tmp_file_path, "wb") as f:
                    f.write(uploaded_file.getvalue())

                tmp_paths.append(tmp_file_path)

            # Process uploaded documents
            for status in process_documents(tmp_paths):
                status_placeholder.info(status)

            status_placeholder.success(
                "✅ Documents processed successfully!"
            )

        except Exception as e:
            status_placeholder.error(
                f"❌ Error processing documents: {str(e)}"
            )

        finally:
            # Clean up temporary files
            for path in tmp_paths:
                try:
                    os.remove(path)
                except OSError:
                    pass

            try:
                os.rmdir(tmp_dir)
            except OSError:
                pass


# Divider
st.markdown("---")


# Main Input - Question
st.subheader("💬 Ask a Question")

query = st.text_input(
    "Type your question here and press Enter:"
)


# Generate Answer
if query:

    try:
        answer, sources = generate_answer(query)

        st.success("✅ Answer Generated!")

        # Display Answer
        st.markdown("### 🧠 Answer")
        st.write(answer)

        # Display Sources
        if sources:

            st.markdown("### 📚 Sources")

            # Handle both list and string formats
            if isinstance(sources, list):

                for source in sources:
                    if source:
                        st.markdown(f"- {source}")

            elif isinstance(sources, str):

                for source in sources.split("\n"):
                    if source.strip():
                        st.markdown(f"- {source.strip()}")

            else:
                st.write(sources)

        else:
            st.info("No sources available for this answer.")

    except RuntimeError:
        st.error(
            "⚠️ You must process the documents first before asking a question."
        )

    except Exception as e:
        st.error(f"❌ An unexpected error occurred: {str(e)}")
