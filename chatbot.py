import streamlit as st
import pandas as pd
import google.generativeai as genai
import matplotlib.pyplot as plt

# ==========================================
# --- 1. CONFIGURATION (SECURE) ---
# ==========================================

# Dataset file (must exist in repo)
DATASET_FILENAME = "1970-2021_DISASTERS.xlsx - emdat data.csv"

# Configure Gemini ONCE using Streamlit Secrets
try:
    genai.configure(api_key=st.secrets["GEMINI_API_KEY"])
except Exception:
    st.error("🚨 Gemini API Key not found. Please set it in Streamlit Secrets.")
    st.stop()

MODEL = genai.GenerativeModel("gemini-2.5-flash")

# ==========================================
# --- 2. PAGE & UI SETUP ---
# ==========================================

st.set_page_config(
    page_title="Disaster Analytics AI",
    page_icon="🌪️",
    layout="centered",
    initial_sidebar_state="expanded"
)

# Hide Streamlit branding
st.markdown("""
<style>
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}
.stChatInput {padding-bottom: 20px;}
</style>
""", unsafe_allow_html=True)

# ==========================================
# --- 3. HELPER FUNCTIONS ---
# ==========================================

@st.cache_data
def load_data(filepath):
    """Loads and preprocesses the dataset."""
    try:
        df = pd.read_csv(filepath)
        numeric_cols = [
            "Total Deaths",
            "Total Damages ('000 US$)",
            "No Injured",
            "Year"
        ]
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
        return df
    except FileNotFoundError:
        return None

def get_gemini_code(query, columns):
    prompt = f"""
Role: Expert Python Data Analyst.

Task:
Write Python code to answer the user's question using a pandas DataFrame named `df`.

DataFrame Columns:
{columns}

User Question:
"{query}"

Rules:
1. Use only the DataFrame `df`.
2. If the result is text or a number, store it in `final_answer` (string).
3. If a plot is requested:
   - Use matplotlib only
   - Call plt.figure()
   - Assign the figure to `plot_fig = plt.gcf()`
   - Set final_answer = "Here is the visualization you requested."
4. 'Total Damages ('000 US$)' values are in thousands.
5. RETURN ONLY EXECUTABLE PYTHON CODE. NO MARKDOWN. NO LANGUAGE TAGS.
"""

    try:
        response = MODEL.generate_content(prompt)
        text = response.text

        # 🔒 SANITIZE GEMINI OUTPUT
        text = text.replace("```python", "")
        text = text.replace("```", "")
        text = text.replace("python\n", "")
        text = text.strip()

        return text
    except Exception as e:
        st.error(f"Gemini error: {e}")
        return None


# ==========================================
# --- 4. APP LOGIC ---
# ==========================================

# Load dataset
df = load_data(DATASET_FILENAME)

# --- SIDEBAR ---
with st.sidebar:
    st.title("📊 Data Dashboard")

    if df is not None:
        st.success("**Status:** Online 🟢")
        st.markdown(f"**Records:** {len(df):,}")
        st.markdown(
            f"**Year Range:** {int(df['Year'].min())} - {int(df['Year'].max())}"
        )

        with st.expander("📂 View Available Columns"):
            st.code("\n".join(df.columns), language="text")

        if st.button("🗑️ Clear Chat History"):
            st.session_state.messages = []
            st.rerun()
    else:
        st.error("**Status:** Offline 🔴")
        st.warning(f"File '{DATASET_FILENAME}' not found.")

# --- MAIN CHAT UI ---
st.title("🌪️ Global Disaster Analytics")
st.caption("Powered by Gemini AI • Historical Data Analysis (1900–2021)")

if df is None:
    st.stop()

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hello! I am ready to analyze the disaster dataset. Ask me anything!"
        }
    ]

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "plot" in msg:
            st.pyplot(msg["plot"])

# Chat input
if user_query := st.chat_input("Ex: What was the deadliest earthquake in 2010?"):

    # Show user message
    st.chat_message("user").markdown(user_query)
    st.session_state.messages.append(
        {"role": "user", "content": user_query}
    )

    # Assistant response
    with st.chat_message("assistant"):
        with st.spinner("Analyzing data..."):

            code_snippet = get_gemini_code(user_query, list(df.columns))

            if not code_snippet:
                st.error("⚠️ Gemini API connection failed.")
                st.stop()

            local_env = {
                "df": df,
                "pd": pd,
                "plt": plt
            }

            try:
                exec(code_snippet, {}, local_env)

                answer = local_env.get(
                    "final_answer",
                    "Analysis completed, but no specific answer was produced."
                )
                fig = local_env.get("plot_fig", None)

                st.markdown(answer)
                if fig:
                    st.pyplot(fig)

                response_data = {
                    "role": "assistant",
                    "content": answer
                }
                if fig:
                    response_data["plot"] = fig

                st.session_state.messages.append(response_data)

            except Exception as e:
                st.error(
                    f"⚠️ Error while executing analysis:\n\n`{str(e)}`"
                )

