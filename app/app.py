from pathlib import Path
import streamlit as st
import streamlit.components.v1 as components


st.set_page_config(
    page_title="DiCE: Discoveries in Climate Exploration",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Remove default streamlit header, footer, and padding
st.markdown(
    """
    <style>
        #MainMenu, header, footer { visibility: hidden; }
        .block-container {
            padding: 0rem !important;
            max-width: 100% !important;
        }
        iframe {
            display: block;
            border: none;
        }
    </style>
""",
    unsafe_allow_html=True,
)

html_path = (
    Path(__file__).parent
    / "dashboard.html"
)
html_content = html_path.read_text(encoding="utf-8")

components.html(html_content, height=1050, scrolling=True)