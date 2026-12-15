
import os
import re
import json
import time
import html
import requests
import streamlit as st
import google.generativeai as genai

from dotenv import load_dotenv
from urllib.parse import urlparse, parse_qs


# ==========================================================
# 1. PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="TL;DW - Too Long, Don't Watch",
    page_icon="✳",
    layout="wide"
)

load_dotenv()


# ==========================================================
# 2. API CONFIGURATION
# ==========================================================

def get_secret(key):
    try:
        return st.secrets.get(key) or os.getenv(key)
    except Exception:
        return os.getenv(key)


GEMINI_API_KEY = get_secret("GEMINI_API_KEY")
SUPADATA_API_KEY = get_secret("SUPADATA_API_KEY")

if not GEMINI_API_KEY:
    st.error("GEMINI_API_KEY is missing. Configure it in Streamlit Secrets.")
    st.stop()

if not SUPADATA_API_KEY:
    st.error("SUPADATA_API_KEY is missing. Configure it in Streamlit Secrets.")
    st.stop()

genai.configure(api_key=GEMINI_API_KEY)

MODEL_NAME = "gemini-3.1-flash-lite"
model = genai.GenerativeModel(MODEL_NAME)


# ==========================================================
# 3. LANGUAGE CONFIGURATION
# ==========================================================

LANGUAGES = {
    "English": "en",
    "Hindi": "hi",
    "Bengali": "bn"
}

SUMMARY_LANGUAGES = [
    "Same as transcript",
    "English",
    "Hindi",
    "Bengali"
]


# ==========================================================
# 4. SESSION STATE
# ==========================================================

DEFAULTS = {
    "source_url": "",
    "transcript": None,
    "transcript_segments": [],
    "summary": None,
    "video_id": None,
    "transcript_language": None,
    "summary_language": None,
    "messages": []
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ==========================================================
# 5. VIDEO URL UTILITIES
# ==========================================================

def get_video_id(url):

    if not url:
        return None

    try:
        parsed = urlparse(url.strip())

        if parsed.hostname in ["youtu.be", "www.youtu.be"]:
            video_id = parsed.path.strip("/").split("/")[0]

        elif parsed.hostname and (
            parsed.hostname.endswith("youtube.com")
            or parsed.hostname.endswith("youtube-nocookie.com")
        ):

            if parsed.path == "/watch":
                video_id = parse_qs(parsed.query).get("v", [None])[0]

            elif parsed.path.startswith("/embed/"):
                video_id = parsed.path.split("/embed/")[1].split("/")[0]

            elif parsed.path.startswith("/shorts/"):
                video_id = parsed.path.split("/shorts/")[1].split("/")[0]

            elif parsed.path.startswith("/live/"):
                video_id = parsed.path.split("/live/")[1].split("/")[0]

            else:
                return None

        else:
            return None

        if video_id and re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
            return video_id

        return None

    except Exception:
        return None


def format_timestamp(seconds):

    seconds = int(seconds)

    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    remaining_seconds = seconds % 60

    if hours:
        return f"{hours:02d}:{minutes:02d}:{remaining_seconds:02d}"

    return f"{minutes:02d}:{remaining_seconds:02d}"


# ==========================================================
# 6. SUPADATA TRANSCRIPT EXTRACTION
# ==========================================================

def extract_transcript_details(youtube_url, selected_language):

    try:

        video_id = get_video_id(youtube_url)

        if not video_id:
            raise ValueError("Invalid YouTube URL.")

        params = {
            "url": youtube_url,
            "mode": "native"
        }

        # Auto-detect when no language is selected
        if selected_language != "Auto-detect":
            params["lang"] = LANGUAGES[selected_language]

        headers = {
            "x-api-key": SUPADATA_API_KEY
        }

        response = requests.get(
            "https://api.supadata.ai/v1/transcript",
            params=params,
            headers=headers,
            timeout=60
        )

        response.raise_for_status()

        data = response.json()

        # Handle asynchronous transcript jobs
        if data.get("jobId"):

            job_id = data["jobId"]

            job_url = (
                f"https://api.supadata.ai/v1/transcript/{job_id}"
            )

            for _ in range(100):

                time.sleep(2)

                job_response = requests.get(
                    job_url,
                    headers=headers,
                    timeout=30
                )

                job_response.raise_for_status()

                job_data = job_response.json()

                if job_data.get("status") == "completed":

                    data = job_data.get("result", job_data)

                    # Some responses expose content at the top level
                    if not data.get("content") and job_data.get("content"):
                        data = job_data

                    break

                elif job_data.get("status") == "failed":

                    raise ValueError(
                        job_data.get("error", "Transcript processing failed.")
                    )

            else:
                raise TimeoutError(
                    "Transcript processing timed out. Please try again."
                )

        actual_language = data.get("lang", "unknown")
        transcript_content = data.get("content", [])

        if isinstance(transcript_content, str):
            raise ValueError(
                "The API returned plain text instead of timestamped segments."
            )

        if not transcript_content:
            raise ValueError(
                "No transcript was found for this video."
            )

        # Verify requested transcript language
        if (
            selected_language != "Auto-detect"
            and actual_language != LANGUAGES[selected_language]
        ):
            raise ValueError(
                f"Requested {selected_language}, but received "
                f"{actual_language}."
            )

        segments = []

        for item in transcript_content:

            text = item.get("text", "")
            offset = item.get("offset", 0)
            duration = item.get("duration", 0)

            if not text.strip():
                continue

            segments.append({
                "text": text,
                "start": float(offset) / 1000,
                "duration": float(duration) / 1000
            })

        if not segments:
            raise ValueError("Transcript contains no usable segments.")

        transcript_text = " ".join(
            segment["text"] for segment in segments
        )

        return {
            "video_id": video_id,
            "text": transcript_text,
            "segments": segments,
            "language": actual_language
        }

    except Exception as e:

        st.error(f"Transcript extraction failed: {str(e)}")
        return None


# ==========================================================
# 7. GEMINI SUMMARY GENERATION
# ==========================================================

def generate_summary(transcript_text, summary_language):

    if summary_language == "Same as transcript":
        language_instruction = (
            "Write the summary in the same language as the transcript."
        )
    else:
        language_instruction = (
            f"Write the entire summary in {summary_language}."
        )

    prompt = f"""
    You are an expert multilingual YouTube video summarizer.

    Analyze the transcript and create a concise, useful summary.

    Instructions:

    1. Identify the most important ideas and information.
    2. Remove filler words, repetitions and irrelevant conversation.
    3. Preserve important names, technical terms, numbers and facts.
    4. Organize the summary into clear bullet points.
    5. Include useful section headings where appropriate.
    6. Do not invent information that is not in the transcript.
    7. Keep the summary informative but concise.

    LANGUAGE INSTRUCTION:
    {language_instruction}

    TRANSCRIPT:
    {transcript_text}
    """

    response = model.generate_content(prompt)

    if not response.text:
        raise ValueError("Gemini returned an empty summary.")

    return response.text


# ==========================================================
# 8. TIMESTAMP-AWARE QUESTION ANSWERING
# ==========================================================

def answer_question(segments, question, answer_language):

    if answer_language == "Same as transcript":
        language_instruction = (
            "Answer in the same language as the transcript."
        )
    else:
        language_instruction = (
            f"Answer in {answer_language}."
        )

    # Include timestamps alongside transcript segments
    timestamped_transcript = ""

    for segment in segments:

        timestamp = format_timestamp(segment["start"])

        timestamped_transcript += (
            f"[{timestamp}] {segment['text']}\n"
        )

    prompt = f"""
    You are an intelligent assistant that answers questions
    about a YouTube video using ONLY its transcript.

    The transcript contains timestamps in HH:MM:SS or MM:SS format.

    USER QUESTION:
    {question}

    INSTRUCTIONS:

    1. Answer the question using only information from the transcript.
    2. Do not make up facts or assume information.
    3. If the answer is not mentioned in the transcript,
       clearly say that it was not mentioned.
    4. Be concise but informative.
    5. Identify the exact timestamps where the answer is discussed.
    6. Return no more than three relevant timestamps.
    7. The timestamps must correspond to actual transcript segments.
    8. {language_instruction}

    RETURN YOUR RESPONSE AS VALID JSON ONLY:

    {{
        "answer": "Your answer here",
        "timestamps": ["00:04:32", "00:05:10"]
    }}

    If the answer is not found, return an empty timestamps list.

    TRANSCRIPT:
    {timestamped_transcript}
    """

    response = model.generate_content(prompt)

    raw_response = response.text.strip()

    # Remove Markdown code fences if Gemini includes them
    raw_response = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        raw_response,
        flags=re.IGNORECASE
    )

    try:

        result = json.loads(raw_response)

        answer = result.get("answer", "")
        raw_timestamps = result.get("timestamps", [])

        if not isinstance(answer, str):
            answer = str(answer)

        if not isinstance(raw_timestamps, list):
            raw_timestamps = []

        # Convert timestamps into seconds
        valid_timestamps = []

        for timestamp in raw_timestamps:

            if not isinstance(timestamp, str):
                continue

            parts = timestamp.strip().split(":")

            if not all(part.isdigit() for part in parts):
                continue

            if len(parts) == 2:
                seconds = int(parts[0]) * 60 + int(parts[1])

            elif len(parts) == 3:
                seconds = (
                    int(parts[0]) * 3600
                    + int(parts[1]) * 60
                    + int(parts[2])
                )

            else:
                continue

            # Only allow timestamps close to actual transcript segments
            if any(
                abs(segment["start"] - seconds) <= 2
                for segment in segments
            ):
                valid_timestamps.append(seconds)

        return {
            "answer": answer,
            "timestamps": sorted(set(valid_timestamps))
        }

    except (json.JSONDecodeError, TypeError, ValueError):

        # Fallback if Gemini does not return valid JSON
        return {
            "answer": raw_response,
            "timestamps": []
        }


# ==========================================================
# 9. DISPLAY CLICKABLE TIMESTAMPS
# ==========================================================

def display_timestamp_links(video_id, timestamps):

    if not timestamps:
        return

    st.markdown("**Jump to these moments:**")

    links = []

    for seconds in timestamps:

        timestamp = format_timestamp(seconds)

        url = (
            f"https://www.youtube.com/watch?v={video_id}"
            f"&t={seconds}s"
        )

        links.append(
            f"[▶ {timestamp}]({url})"
        )

    st.markdown(" · ".join(links))


# ==========================================================
# 10. CUSTOM RETRO-POP DESIGN
# ==========================================================

st.markdown("""
<style>

@import url(
'https://fonts.googleapis.com/css2?family=Bungee&family=Lilita+One&display=swap'
);

:root {
    --aqua: #19D9CC;
    --lime: #B9FF0A;
    --pink: #FF3295;
    --black: #080808;
}

/* Main background */

.stApp {
    background: var(--aqua);
    color: var(--black);
}

/* Main content */

.block-container {
    max-width: 1120px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

/* Typography */

html, body, [class*="css"] {
    font-family: 'Lilita One', sans-serif !important;
    color: var(--black);
}

h1, h2, h3 {
    font-family: 'Bungee', sans-serif !important;
    color: var(--black) !important;
}

/* Navigation */

.navbar {
    background: var(--lime);
    border: 3px solid var(--black);
    border-radius: 25px;
    padding: 14px 25px;
    box-shadow: 7px 7px 0 var(--black);
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 35px;
    color: var(--black);
}

.brand {
    font-family: 'Bungee', sans-serif;
    font-size: 17px;
}

.logo {
    background: var(--pink);
    border: 3px solid var(--black);
    border-radius: 15px;
    padding: 7px 12px;
    margin-right: 10px;
    display: inline-block;
}

/* Hero */

.hero {
    background: var(--lime);
    border: 3px solid var(--black);
    border-radius: 27px;
    box-shadow: 7px 7px 0 var(--black);
    padding: 45px 30px;
    text-align: center;
    margin-bottom: 30px;
}

.hero h1 {
    font-family: 'Bungee', sans-serif !important;
    font-size: clamp(32px, 6vw, 65px);
    line-height: 1.2;
    margin: 0 0 15px 0;
    color: var(--black) !important;
}

.hero p {
    font-size: 21px;
    line-height: 1.5;
    max-width: 650px;
    margin: auto;
    color: var(--black);
}

/* Inputs */

.stTextInput input {
    background: var(--aqua) !important;
    border: 3px solid var(--black) !important;
    border-radius: 17px !important;
    color: var(--black) !important;
    font-family: 'Lilita One', sans-serif !important;
    font-size: 17px !important;
    min-height: 48px;
}

.stTextInput input::placeholder {
    color: #245B55 !important;
}

/* Select boxes */

.stSelectbox div[data-baseweb="select"] {
    background: var(--aqua) !important;
    border: 2px solid var(--black) !important;
    border-radius: 12px !important;
    color: var(--black) !important;
}

/* Buttons */

.stButton > button,
.stFormSubmitButton > button {
    background: var(--pink) !important;
    color: var(--black) !important;
    border: 3px solid var(--black) !important;
    border-radius: 16px !important;
    box-shadow: 4px 4px 0 var(--black);
    font-family: 'Bungee', sans-serif !important;
    font-size: 13px !important;
    min-height: 45px;
    transition: 0.2s ease;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    transform: translate(3px, 3px);
    box-shadow: 1px 1px 0 var(--black);
}

/* Cards */

[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--lime) !important;
    border: 3px solid var(--black) !important;
    border-radius: 23px !important;
    box-shadow: 6px 6px 0 var(--black);
    padding: 20px !important;
}

/* Section headings */

.section-title {
    font-family: 'Bungee', sans-serif;
    font-size: 19px;
    color: var(--black);
    margin-bottom: 15px;
}

/* YouTube player */

[data-testid="stVideo"] {
    border: 3px solid var(--black);
    border-radius: 15px;
    overflow: hidden;
    margin-bottom: 18px;
}

/* Chat */

[data-testid="stChatMessage"] {
    background: rgba(0,0,0,0.07);
    border: 2px solid var(--black);
    border-radius: 15px;
    margin-bottom: 12px;
}

/* Chat input */

.stChatInput textarea {
    background: var(--aqua) !important;
    color: var(--black) !important;
    border: 2px solid var(--black) !important;
    border-radius: 14px !important;
    font-family: 'Lilita One', sans-serif !important;
}

/* Links */

a {
    color: var(--black) !important;
    font-weight: bold;
}

/* Images */

.stImage img {
    border: 3px solid var(--black);
    border-radius: 15px;
}

/* Footer */

#MainMenu, footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# ==========================================================
# 11. NAVIGATION BAR
# ==========================================================

st.markdown("""
<div class="navbar">
    <div class="brand">
        <span class="logo">TL;DW</span>
        TOO LONG, DON'T WATCH
    </div>
    <div style="font-weight:bold;">
        WATCH LESS. KNOW MORE.
    </div>
</div>
""", unsafe_allow_html=True)


# ==========================================================
# 12. HERO SECTION
# ==========================================================

st.markdown("""
<div class="hero">
    <h1>SKIP THE WATCH.</h1>
    <p>
        Paste any YouTube link. Get a sharp summary
        in seconds, then ask the video anything.
    </p>
</div>
""", unsafe_allow_html=True)


# ==========================================================
# 13. VIDEO INPUT AND LANGUAGE SELECTION
# ==========================================================

youtube_url = st.text_input(
    "PASTE YOUR YOUTUBE LINK",
    placeholder="https://youtube.com/watch?v=...",
    key="youtube_url_input"
)

col1, col2 = st.columns(2)

with col1:

    transcript_language = st.selectbox(
        "TRANSCRIPT LANGUAGE",
        ["Auto-detect", "English", "Hindi", "Bengali"]
    )

with col2:

    summary_language = st.selectbox(
        "SUMMARY LANGUAGE",
        SUMMARY_LANGUAGES
    )


video_id = get_video_id(youtube_url) if youtube_url else None


# Reset previous video when URL changes

if youtube_url != st.session_state.source_url:

    st.session_state.source_url = youtube_url

    st.session_state.transcript = None
    st.session_state.transcript_segments = []
    st.session_state.summary = None
    st.session_state.video_id = None
    st.session_state.transcript_language = None
    st.session_state.summary_language = None
    st.session_state.messages = []


# ==========================================================
# 14. GENERATE SUMMARY
# ==========================================================

if st.button("SUMMARISE ↗", use_container_width=True):

    if not youtube_url:
        st.warning("Please paste a YouTube URL.")

    elif not video_id:
        st.error("Please enter a valid YouTube URL.")

    else:

        with st.spinner("Fetching your video transcript..."):

            result = extract_transcript_details(
                youtube_url,
                transcript_language
            )

        if result:

            st.session_state.transcript = result["text"]

            st.session_state.transcript_segments = (
                result["segments"]
            )

            st.session_state.video_id = result["video_id"]

            st.session_state.transcript_language = (
                result["language"]
            )

            st.session_state.summary_language = (
                summary_language
            )

            st.session_state.messages = []

            with st.spinner("Gemini is summarising your video..."):

                try:

                    summary = generate_summary(
                        result["text"],
                        summary_language
                    )

                    st.session_state.summary = summary

                    st.success("Your summary is ready! ✳")

                except Exception as e:

                    st.error(f"Summary generation failed: {str(e)}")


# ==========================================================
# 15. SUMMARY AND Q&A CARDS
# ==========================================================

if st.session_state.summary:

    st.write("")

    summary_col, qa_col = st.columns(
        [1, 1],
        gap="medium"
    )

    # ------------------------------------------------------
    # SUMMARY CARD WITH EMBEDDED YOUTUBE PLAYER
    # ------------------------------------------------------

    with summary_col:

        with st.container(border=True):

            st.markdown(
                '<div class="section-title">1 · SUMMARY</div>',
                unsafe_allow_html=True
            )

            # Actual YouTube video player
            video_url = (
                f"https://www.youtube.com/watch?v="
                f"{st.session_state.video_id}"
            )

            st.video(video_url)

            # Generated summary
            st.markdown(
                st.session_state.summary
            )

            st.markdown("---")

            st.caption(
                "YOUR VIDEO, WITHOUT THE EXTRA MINUTES."
            )

    # ------------------------------------------------------
    # ASK ANYTHING CARD
    # ------------------------------------------------------

    with qa_col:

        with st.container(border=True):

            st.markdown(
                '<div class="section-title">2 · ASK ANYTHING</div>',
                unsafe_allow_html=True
            )

            # Display conversation history
            for message in st.session_state.messages:

                with st.chat_message(message["role"]):

                    st.markdown(message["content"])

                    if message["role"] == "assistant":

                        display_timestamp_links(
                            st.session_state.video_id,
                            message.get("timestamps", [])
                        )

            # Question input
            with st.form(
                "question_form",
                clear_on_submit=True
            ):

                question = st.text_input(
                    "YOUR QUESTION",
                    placeholder="Was this mentioned in the video?",
                    label_visibility="collapsed"
                )

                ask_button = st.form_submit_button(
                    "ASK ANYTHING ↗",
                    use_container_width=True
                )

            if ask_button and question.strip():

                st.session_state.messages.append({
                    "role": "user",
                    "content": question
                })

                with st.spinner("Finding the answer in your video..."):

                    try:

                        result = answer_question(
                            st.session_state.transcript_segments,
                            question,
                            st.session_state.summary_language
                        )

                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": result["answer"],
                            "timestamps": result["timestamps"]
                        })

                        st.rerun()

                    except Exception as e:

                        st.error(
                            f"Unable to answer your question: {str(e)}"
                        )


# ==========================================================
# 16. FOOTER
# ==========================================================

st.markdown("""
<div style="
    text-align:center;
    margin-top:45px;
    font-family:'Bungee',sans-serif;
    font-size:12px;
    letter-spacing:2px;
    color:#080808;
">
    WATCH LESS · KNOW MORE · ✳
</div>
""", unsafe_allow_html=True)
