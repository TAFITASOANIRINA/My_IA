# =============================================================================
# MY AI - Espace Personnel d'Analyse
# Fichier : app.py
# Usage   : streamlit run app.py
# =============================================================================
# Dépendances à installer :
#   pip install streamlit google-generativeai requests
# =============================================================================

import streamlit as st
import requests
import json
import time

# ──────────────────────────────────────────────────────────────────────────────
# CONFIGURATION DE LA PAGE
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="My AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────────────────────
# CSS PERSONNALISÉ  (thème sombre, terminaux, minimal)
# ──────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Fond général */
    .stApp { background-color: #0d1117; color: #c9d1d9; }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #161b22;
        border-right: 1px solid #30363d;
    }

    /* Titres */
    h1 { color: #58a6ff !important; letter-spacing: -0.5px; }
    h2, h3 { color: #8b949e !important; }

    /* Boutons */
    .stButton > button {
        background: #238636;
        color: #fff;
        border: none;
        border-radius: 6px;
        font-weight: 600;
        transition: background 0.2s;
    }
    .stButton > button:hover { background: #2ea043; }

    /* Bouton Vibe Chain */
    .vibe-btn > button {
        background: linear-gradient(135deg, #6e40c9, #d160a0) !important;
        color: #fff !important;
    }
    .vibe-btn > button:hover {
        background: linear-gradient(135deg, #8957e5, #f778ba) !important;
    }

    /* Zones de réponse */
    .response-box {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 8px;
        padding: 16px;
        margin-top: 8px;
        font-family: 'Courier New', monospace;
        font-size: 0.9rem;
        white-space: pre-wrap;
        line-height: 1.6;
    }
    .response-label {
        font-size: 0.75rem;
        color: #8b949e;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 4px;
    }

    /* Chips de statut */
    .status-ok  { color: #3fb950; font-weight: 600; }
    .status-err { color: #f85149; font-weight: 600; }

    /* Séparateur discret */
    hr { border-color: #30363d !important; }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────────
# CONSTANTES – MODÈLES DISPONIBLES
# ──────────────────────────────────────────────────────────────────────────────

GEMINI_MODELS = [
    "gemini-1.5-flash",
    "gemini-1.5-pro",
    "gemini-2.0-flash-exp",
]

OPENROUTER_MODELS = [
    "meta-llama/llama-3-8b-instruct:free",
    "meta-llama/llama-3.1-8b-instruct:free",
    "mistralai/mistral-7b-instruct:free",
    "microsoft/phi-3-mini-128k-instruct:free",
    "google/gemma-2-9b-it:free",
    "qwen/qwen-2-7b-instruct:free",
]

# Prompt système pour la fonction Vibe Chain
VIBE_CHAIN_SYSTEM_PROMPT = (
    "Analyse la réponse précédente. "
    "Cherche les patterns d'algorithmes sous-optimaux ou les failles de logique. "
    "Propose une structure plus élégante."
)


# ──────────────────────────────────────────────────────────────────────────────
# FONCTIONS API
# ──────────────────────────────────────────────────────────────────────────────

def call_gemini(api_key: str, model: str, prompt: str, system_prompt: str = "") -> str:
    """
    Appelle l'API Google Gemini via la bibliothèque officielle google-generativeai.
    """
    try:
        import google.generativeai as genai

        genai.configure(api_key=api_key)

        if system_prompt:
            gemini_model = genai.GenerativeModel(
                model_name=model,
                system_instruction=system_prompt,
            )
        else:
            gemini_model = genai.GenerativeModel(model_name=model)

        response = gemini_model.generate_content(prompt)
        return response.text

    except ImportError:
        return "❌ Erreur : `google-generativeai` non installé. Fais : pip install google-generativeai"
    except Exception as e:
        return f"❌ Erreur Gemini : {str(e)}"


def call_openrouter(api_key: str, model: str, prompt: str, system_prompt: str = "") -> str:
    """
    Appelle l'API OpenRouter via des requêtes HTTP simples (requests).
    """
    url = "https://openrouter.ai/api/v1/chat/completions"

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://my-ai-personal.app",
        "X-Title": "My AI Personal",
    }

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.7,
        "max_tokens": 2048,
    }

    try:
        response = requests.post(url, headers=headers, json=payload, timeout=60)
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"]

    except requests.exceptions.Timeout:
        return "❌ Erreur : Timeout — le modèle a mis trop de temps à répondre."
    except requests.exceptions.HTTPError as e:
        return f"❌ Erreur HTTP OpenRouter ({response.status_code}) : {response.text}"
    except KeyError:
        return f"❌ Réponse inattendue d'OpenRouter : {json.dumps(data, indent=2)}"
    except Exception as e:
        return f"❌ Erreur OpenRouter : {str(e)}"


def call_model(provider: str, api_keys: dict, model: str,
               prompt: str, system_prompt: str = "") -> str:
    """
    Dispatcher : route l'appel vers le bon provider.
    """
    if provider == "Gemini":
        if not api_keys.get("gemini"):
            return "❌ Clé API Gemini manquante. Configure-la dans la sidebar."
        return call_gemini(api_keys["gemini"], model, prompt, system_prompt)

    elif provider == "OpenRouter":
        if not api_keys.get("openrouter"):
            return "❌ Clé API OpenRouter manquante. Configure-la dans la sidebar."
        return call_openrouter(api_keys["openrouter"], model, prompt, system_prompt)

    else:
        return "❌ Provider inconnu."


# ──────────────────────────────────────────────────────────────────────────────
# SIDEBAR – CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    st.markdown("---")

    st.markdown("### 🔑 Clés API")

    gemini_key = st.text_input(
        "Google Gemini",
        type="password",
        placeholder="AIza...",
        help="Obtiens ta clé sur https://aistudio.google.com/apikey",
    )

    openrouter_key = st.text_input(
        "OpenRouter",
        type="password",
        placeholder="sk-or-...",
        help="Obtiens ta clé sur https://openrouter.ai/keys",
    )

    st.markdown("---")

    st.markdown("### 🤖 Modèle Principal")

    provider_main = st.selectbox(
        "Provider",
        options=["Gemini", "OpenRouter"],
        index=0,
        key="provider_main",
    )

    if provider_main == "Gemini":
        model_main = st.selectbox("Modèle", GEMINI_MODELS, key="model_main")
    else:
        model_main = st.selectbox("Modèle", OPENROUTER_MODELS, key="model_main_or")

    st.markdown("---")

    st.markdown("### 🌀 Vibe Chain (2ème modèle)")
    st.caption("Analyse critique automatique de la première réponse.")

    provider_vibe = st.selectbox(
        "Provider",
        options=["OpenRouter", "Gemini"],
        index=0,
        key="provider_vibe",
    )

    if provider_vibe == "OpenRouter":
        model_vibe = st.selectbox("Modèle", OPENROUTER_MODELS, key="model_vibe")
    else:
        model_vibe = st.selectbox("Modèle", GEMINI_MODELS, key="model_vibe_g")

    st.markdown("---")
    st.caption("My AI · Usage personnel · v1.0")


# ──────────────────────────────────────────────────────────────────────────────
# ZONE PRINCIPALE
# ──────────────────────────────────────────────────────────────────────────────

st.title("🧠 My AI — Espace Personnel d'Analyse")
st.markdown(
    "<span style='color:#8b949e;font-size:0.9rem'>"
    "Vibe coding · Pattern analysis · Algorithm observation"
    "</span>",
    unsafe_allow_html=True,
)
st.markdown("---")

user_input = st.text_area(
    "📝 Ta question, ton code, ou ton prompt :",
    height=220,
    placeholder=(
        "Ex: Voici mon code Python...\n"
        "Ou: Explique-moi le pattern Observer en détail.\n"
        "Ou: Analyse cet algorithme de tri et propose une optimisation."
    ),
)

with st.expander("🛠️ Prompt système personnalisé (optionnel)"):
    custom_system = st.text_area(
        "Instruction système pour le modèle principal :",
        height=80,
        placeholder="Ex: Tu es un expert en algorithmes. Réponds de manière concise et structurée.",
    )

st.markdown("")

col1, col2, col3 = st.columns([2, 2, 1])

with col1:
    run_main = st.button("🚀 Analyser", use_container_width=True)

with col2:
    st.markdown('<div class="vibe-btn">', unsafe_allow_html=True)
    run_vibe = st.button("🌀 Vibe Chain", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

with col3:
    clear_btn = st.button("🗑️ Reset", use_container_width=True)

if clear_btn:
    for key in ["main_response", "vibe_response"]:
        if key in st.session_state:
            del st.session_state[key]
    st.rerun()

api_keys = {
    "gemini": gemini_key,
    "openrouter": openrouter_key,
}

# ──────────────────────────────────────────────────────────────────────────────
# LOGIQUE – BOUTON ANALYSER
# ──────────────────────────────────────────────────────────────────────────────
if run_main:
    if not user_input.strip():
        st.warning("⚠️ Entre un prompt avant de lancer l'analyse.")
    else:
        with st.spinner(f"🔄 {model_main} réfléchit..."):
            start = time.time()
            response = call_model(
                provider=provider_main,
                api_keys=api_keys,
                model=model_main,
                prompt=user_input,
                system_prompt=custom_system,
            )
            elapsed = round(time.time() - start, 2)

        st.session_state["main_response"] = response
        st.session_state["main_elapsed"] = elapsed
        if "vibe_response" in st.session_state:
            del st.session_state["vibe_response"]

# ──────────────────────────────────────────────────────────────────────────────
# LOGIQUE – BOUTON VIBE CHAIN
# ──────────────────────────────────────────────────────────────────────────────
if run_vibe:
    if "main_response" not in st.session_state:
        st.warning("⚠️ Lance d'abord une analyse principale avant Vibe Chain.")
    else:
        vibe_prompt = (
            f"Voici la réponse du modèle principal :\n\n"
            f"{st.session_state['main_response']}"
        )

        with st.spinner(f"🌀 {model_vibe} analyse les patterns..."):
            start = time.time()
            vibe_response = call_model(
                provider=provider_vibe,
                api_keys=api_keys,
                model=model_vibe,
                prompt=vibe_prompt,
                system_prompt=VIBE_CHAIN_SYSTEM_PROMPT,
            )
            elapsed_vibe = round(time.time() - start, 2)

        st.session_state["vibe_response"] = vibe_response
        st.session_state["vibe_elapsed"] = elapsed_vibe

# ──────────────────────────────────────────────────────────────────────────────
# AFFICHAGE DES RÉPONSES
# ──────────────────────────────────────────────────────────────────────────────

if "main_response" in st.session_state:
    st.markdown("---")
    elapsed_str = st.session_state.get("main_elapsed", "?")

    st.markdown(
        f"<div class='response-label'>"
        f"🤖 Réponse principale · {provider_main} / {model_main} · "
        f"<span class='status-ok'>{elapsed_str}s</span>"
        f"</div>",
        unsafe_allow_html=True,
    )

    st.markdown(st.session_state["main_response"])

    with st.expander("📋 Voir en mode texte brut (copie facile)"):
        st.code(st.session_state["main_response"], language=None)


if "vibe_response" in st.session_state:
    st.markdown("---")
    elapsed_vibe_str = st.session_state.get("vibe_elapsed", "?")

    st.markdown(
        f"<div class='response-label'>"
        f"🌀 Analyse Vibe Chain · {provider_vibe} / {model_vibe} · "
        f"<span class='status-ok'>{elapsed_vibe_str}s</span>"
        f"</div>",
        unsafe_allow_html=True,
    )

    st.markdown(st.session_state["vibe_response"])

    with st.expander("📋 Voir en mode texte brut (copie facile)"):
        st.code(st.session_state["vibe_response"], language=None)


# ──────────────────────────────────────────────────────────────────────────────
# FOOTER
# ──────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#484f58;font-size:0.8rem'>"
    "My AI · Solo workspace · Les clés API ne sont jamais stockées sur disque."
    "</div>",
    unsafe_allow_html=True,
)
