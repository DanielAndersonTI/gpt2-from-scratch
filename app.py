"""Chat interface to generate text and measure the BPB of a checkpoint.

Run with `python -m streamlit run app.py` and open http://localhost:8501.
Only the repository and the `.pt` files are needed: the tokenizer comes from
`tokenizer_16k/`, versioned, and the 287 MB corpus stays out.

The screen mimics a chat: messages sit in the central column and the input box
sits at the bottom. The settings button at the top opens the panel with the
checkpoint, temperature, top-k, top-p, number of tokens and seed. The BPB button
opens the measurement of a pasted text, with the same functions the command
line uses, `gerar` and `bpb_de_ids`. The interface text is in English; code
comments follow the project's Portuguese convention.

Colors: blue #2864AE, yellow #FABD10 and orange #EF5E25, taken from the UFCG
institutional page. There is no published Virtus brand manual, so the
institutional palette stands in, and the tokens at the top of the CSS are the
only place to change. The light theme is pinned in `.streamlit/config.toml`;
without it the app follows the browser's dark mode and the labels turn dark on
dark.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import streamlit as st
import torch

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ))

from src.data import TokenizadorUFCG, localizar_tokenizador  # noqa: E402
from src.evaluate import bpb_de_ids, carregar_checkpoint, texto_para_ids  # noqa: E402
from src.generate import gerar  # noqa: E402
from src.seeds import set_seed  # noqa: E402

TITULO = "Chat-GPT 2 from Scratch by Daniel Anderson - UFCG"

PROMPTS_DO_ENUNCIADO = [
    "Nos últimos anos,",
    "Este trabalho tem como objetivo",
    "No contexto brasileiro,",
]

PASTAS_PADRAO = [
    RAIZ / "checkpoints",
    Path.home() / "Meu Drive" / "LLM_Final" / "checkpoints",
    Path.home() / "My Drive" / "LLM_Final" / "checkpoints",
    Path.home() / "OneDrive" / "Meu Drive" / "LLM_Final" / "checkpoints",
    Path.home() / "OneDrive" / "Documentos" / "LLM_Final" / "checkpoints",
]

CSS = """
<style>
:root {
  --ufcg-azul: #2864AE;
  --ufcg-azul-escuro: #1B4A82;
  --ufcg-amarelo: #FABD10;
  --ufcg-laranja: #EF5E25;
  --fundo: #F4F7FB;
  --superficie: #FFFFFF;
  --borda: #DCE5F0;
  --texto: #1F2933;
  --texto-suave: #5B6B7C;
}

.stApp { background: var(--fundo); color: var(--texto); }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"],
[data-testid="stAppDeployButton"],
[data-testid="stStatusWidget"] { display: none !important; }
[data-testid="stBottom"], [data-testid="stBottomBlockContainer"] { background: var(--fundo) !important; }
.block-container { max-width: 820px; padding-top: 1.4rem; padding-bottom: 6rem; }

.topo { border-left: 6px solid var(--ufcg-amarelo); padding: 2px 0 2px 14px; }
.topo h1 { font-size: 1.55rem; margin: 0; color: var(--ufcg-azul-escuro); line-height: 1.25; }
.topo p { margin: 6px 0 0; color: var(--texto-suave); font-size: 0.92rem; }

[data-testid="stChatMessage"] {
  background: var(--superficie);
  border: 1px solid var(--borda);
  border-radius: 14px;
  padding: 10px 14px;
  color: var(--texto);
  box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04);
}
[data-testid="stChatMessage"] * { color: var(--texto); }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
  background: var(--ufcg-azul);
  border-color: var(--ufcg-azul);
  margin-left: auto;
  width: fit-content;
  max-width: 82%;
  flex-direction: row-reverse;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) * {
  color: #FFFFFF;
}

[data-testid="stChatInput"],
[data-testid="stChatInput"] > div { background: var(--superficie) !important; }
[data-testid="stChatInput"] textarea {
  color: var(--texto) !important;
  background: var(--superficie) !important;
  caret-color: var(--ufcg-azul);
  border-radius: 12px;
}
[data-testid="stChatInput"] textarea::placeholder { color: var(--texto-suave); }

.stButton > button {
  background: var(--superficie) !important;
  color: var(--ufcg-azul-escuro) !important;
  border: 1px solid var(--borda) !important;
  border-radius: 10px;
  font-weight: 500;
}
.stButton > button:hover {
  border-color: var(--ufcg-azul) !important;
  color: var(--ufcg-azul) !important;
}
.stButton > button[kind="primary"] {
  background: var(--ufcg-azul) !important;
  border-color: var(--ufcg-azul) !important;
  color: #FFFFFF !important;
}
.stButton > button[kind="primary"]:hover {
  background: var(--ufcg-azul-escuro) !important;
  border-color: var(--ufcg-azul-escuro) !important;
}

[data-testid="stMetricValue"] { color: var(--ufcg-azul-escuro); }
h1, h2, h3 { color: var(--ufcg-azul-escuro); }
</style>
"""


def checkpoints(pasta: str) -> list[Path]:
    caminho = Path(pasta).expanduser()
    if not caminho.is_dir():
        return []
    return sorted(caminho.glob("*.pt"))


def pasta_inicial() -> str:
    """Primeira pasta que de fato tem checkpoint; senão, a primeira que existe."""
    existentes = [p for p in PASTAS_PADRAO if p.is_dir()]
    for pasta in existentes:
        if any(pasta.glob("*.pt")):
            return str(pasta)
    return str(existentes[0]) if existentes else "checkpoints"


@st.cache_resource(max_entries=2, show_spinner="Loading checkpoint...")
def carregar(caminho: str):
    """Modelo, configuração e tokenizador, guardados entre relances da página.

    O cache guarda dois checkpoints, não cinco: cada arquivo ocupa 137 a 213 MB,
    e trocar de modelo no painel não deve encher a memória do notebook.
    """
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, estado = carregar_checkpoint(caminho, dispositivo)
    tokenizador = TokenizadorUFCG(localizar_tokenizador(cfg.run.work_dir))
    return dispositivo, model, cfg, tokenizador, estado


def carregar_atual():
    """Devolve o pacote do checkpoint escolhido, ou None com o erro já mostrado."""
    caminho = st.session_state.get("checkpoint")
    if not caminho:
        st.error("Choose a checkpoint in Settings.")
        return None
    pacote = carregar(caminho)
    _, _, cfg, tokenizador, _ = pacote
    if tokenizador.n_vocab != cfg.model.vocab_size:
        st.error(
            f"The tokenizer has {tokenizador.n_vocab} tokens and the model expects "
            f"{cfg.model.vocab_size}. Point it to the tokenizer used in training."
        )
        return None
    return pacote


def iniciar_estado() -> None:
    padroes = {
        "pasta": pasta_inicial(),
        "checkpoint": None,
        "temperatura": 0.8,
        "top_k": 50,
        "top_p": 0.95,
        "max_tokens": 100,
        "semente": 123,
        "mensagens": [
            {
                "papel": "assistant",
                "texto": (
                    "Hi. I am a GPT-2 with 11.4 million parameters, trained from "
                    "scratch on UFCG paper introductions with a 16,000-token "
                    "vocabulary. Write the beginning of a text and I will continue "
                    "it. In Settings you pick the checkpoint and adjust sampling."
                ),
            }
        ],
    }
    for chave, valor in padroes.items():
        if chave not in st.session_state:
            st.session_state[chave] = valor

    if st.session_state.checkpoint is None:
        arquivos = checkpoints(st.session_state.pasta)
        if arquivos:
            st.session_state.checkpoint = str(arquivos[0])


@st.dialog("Settings", width="large")
def configurar() -> None:
    """Painel de ajustes. Os widgets têm chave `form_*` porque o Streamlit
    apaga o estado de widget que sai da tela; a configuração persistida fica
    nas chaves sem prefixo, copiada só quando o usuário aplica."""
    pasta = st.text_input(
        "Checkpoint folder", value=st.session_state.pasta, key="form_pasta"
    )
    arquivos = checkpoints(pasta)
    escolhido = None
    if arquivos:
        nomes = [arquivo.name for arquivo in arquivos]
        atual = Path(st.session_state.checkpoint).name if st.session_state.checkpoint else nomes[0]
        indice = nomes.index(atual) if atual in nomes else 0
        escolhido = st.selectbox("Checkpoint", nomes, index=indice)
    else:
        st.error("No .pt file in that folder.")

    temperatura = st.slider(
        "Temperature",
        0.0,
        1.5,
        value=st.session_state.temperatura,
        step=0.05,
        key="form_temperatura",
        help="0 is greedy decoding: always the most likely token. Above 1 the distribution flattens.",
    )
    top_k = st.slider(
        "Top-k", 0, 100, value=st.session_state.top_k, key="form_top_k", help="0 turns the cut off."
    )
    top_p = st.slider(
        "Top-p", 0.5, 1.0, value=st.session_state.top_p, step=0.01, key="form_top_p", help="1.0 turns the cut off."
    )
    max_tokens = st.slider(
        "New tokens", 10, 300, value=st.session_state.max_tokens, step=10, key="form_max_tokens"
    )
    semente = st.number_input(
        "Seed", min_value=0, value=st.session_state.semente, step=1, key="form_semente"
    )

    if st.button("Apply", type="primary", use_container_width=True):
        st.session_state.pasta = pasta
        st.session_state.checkpoint = (
            str(Path(pasta).expanduser() / escolhido) if escolhido else None
        )
        st.session_state.temperatura = temperatura
        st.session_state.top_k = top_k
        st.session_state.top_p = top_p
        st.session_state.max_tokens = max_tokens
        st.session_state.semente = semente
        st.rerun()


@st.dialog("BPB of a text")
def medir_bpb() -> None:
    st.write(
        "BPB is the loss in bits per byte, comparable across tokenizers. Each "
        "window has the training context, and the tail that does not fill a "
        "window is left out, as in validation."
    )
    st.text_area(
        "Text to measure",
        height=220,
        key="texto_bpb",
        placeholder="Paste a text from the same genre as the corpus: paper introductions.",
    )
    st.radio(
        "Format",
        ["auto", "corrido", "linhas"],
        horizontal=True,
        key="formato_bpb",
        help=(
            "auto uses lines when the text contains the <|endoftext|> marker and "
            "continuous text when it does not. linhas treats each document "
            "separately, as in the corpus; corrido encodes the text as one piece."
        ),
    )

    if st.button("Calculate", type="primary", use_container_width=True):
        pacote = carregar_atual()
        texto = st.session_state.texto_bpb
        if pacote is None or not texto.strip():
            return
        dispositivo, model, cfg, tokenizador, _ = pacote
        ids = texto_para_ids(tokenizador, texto, st.session_state.formato_bpb)
        try:
            bpb, perda, ppl, n_tokens, n_bytes = bpb_de_ids(
                model, cfg, dispositivo, tokenizador, ids, num_workers=0
            )
        except ValueError as erro:
            st.warning(str(erro))
            return

        colunas = st.columns(2)
        colunas[0].metric("BPB", f"{bpb:.4f}")
        colunas[1].metric("Perplexity", f"{ppl:.2f}")
        st.caption(
            f"Loss {perda:.4f} · {n_tokens:,} tokens evaluated out of {len(ids):,} · "
            f"{n_bytes:,} bytes"
        )


st.set_page_config(page_title=TITULO, layout="centered", initial_sidebar_state="collapsed")
st.markdown(CSS, unsafe_allow_html=True)
iniciar_estado()

coluna_titulo, coluna_botoes = st.columns([3, 1], vertical_alignment="center")
with coluna_titulo:
    st.markdown(
        f'<div class="topo"><h1>{TITULO}</h1>'
        "<p>GPT-2 with 11.4M parameters trained from scratch on UFCG introductions</p></div>",
        unsafe_allow_html=True,
    )
with coluna_botoes:
    if st.button("Settings", use_container_width=True):
        configurar()
    if st.button("Measure BPB", use_container_width=True):
        medir_bpb()

pacote = carregar_atual()

for mensagem in st.session_state.mensagens:
    with st.chat_message(mensagem["papel"]):
        st.markdown(mensagem["texto"])

if prompt := st.chat_input("Write the beginning of a text"):
    st.session_state.mensagens.append({"papel": "user", "texto": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        if pacote is None:
            st.error("Without a checkpoint there is nothing to generate.")
        else:
            dispositivo, model, cfg, tokenizador, _ = pacote
            set_seed(int(st.session_state.semente), deterministic=False)
            inicio = time.perf_counter()
            with st.spinner("Generating..."):
                texto = gerar(
                    model,
                    tokenizador,
                    prompt,
                    max_new_tokens=int(st.session_state.max_tokens),
                    temperature=float(st.session_state.temperatura),
                    top_k=int(st.session_state.top_k),
                    top_p=float(st.session_state.top_p),
                )
            segundos = time.perf_counter() - inicio
            st.markdown(texto)
            st.caption(
                f"{cfg.run.name} · T={st.session_state.temperatura} · "
                f"top-k={st.session_state.top_k} · top-p={st.session_state.top_p} · "
                f"{segundos:.1f} s"
            )
            st.session_state.mensagens.append({"papel": "assistant", "texto": texto})
