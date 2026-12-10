"""Interface local para gerar texto e medir o BPB de um checkpoint.

Roda com `streamlit run app.py`, que abre em http://localhost:8501. São
necessários apenas o repositório e os arquivos `.pt`: o tokenizador vem de
`tokenizer_16k/`, versionado, e o corpus de 287 MB fica de fora. A interface
usa as mesmas funções da linha de comando, `gerar` e `bpb_de_ids`, então o
número que aparece aqui é o mesmo que o `evaluate.py` imprime.

O modelo roda em CPU quando não há GPU, e é o caso do notebook: a geração de
100 tokens leva segundos, não minutos.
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

PROMPTS_DO_ENUNCIADO = [
    "Nos últimos anos,",
    "Este trabalho tem como objetivo",
    "No contexto brasileiro,",
]

# Pastas onde os checkpoints costumam estar: a do repositório e a cópia do Drive
# em cada sistema. A primeira que existir vira o valor inicial do campo.
PASTAS_PADRAO = [
    RAIZ / "checkpoints",
    Path.home() / "Meu Drive" / "LLM_Final" / "checkpoints",
    Path.home() / "My Drive" / "LLM_Final" / "checkpoints",
    Path.home() / "OneDrive" / "Meu Drive" / "LLM_Final" / "checkpoints",
    Path.home() / "OneDrive" / "Documentos" / "LLM_Final" / "checkpoints",
]


@st.cache_resource(show_spinner="Carregando o checkpoint...")
def carregar(caminho: str, caminho_tokenizador: str | None):
    """Modelo, configuração e tokenizador, guardados entre reruns do Streamlit."""
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, estado = carregar_checkpoint(caminho, dispositivo)
    tokenizador = TokenizadorUFCG(localizar_tokenizador(cfg.run.work_dir, caminho_tokenizador))
    return dispositivo, model, cfg, tokenizador, estado


def listar_checkpoints(pasta: str) -> list[Path]:
    caminho = Path(pasta).expanduser()
    if not caminho.is_dir():
        return []
    return sorted(caminho.glob("*.pt"))


def pasta_inicial() -> str:
    """Primeira pasta que de fato tem checkpoint; senão, a primeira que existe.

    A pasta `checkpoints/` do repositório existe mesmo vazia, e apontar para ela
    esconderia a cópia do Drive, que é onde os arquivos estão de verdade.
    """
    existentes = [p for p in PASTAS_PADRAO if p.is_dir()]
    for pasta in existentes:
        if any(pasta.glob("*.pt")):
            return str(pasta)
    return str(existentes[0]) if existentes else "checkpoints"


st.set_page_config(page_title="GPT-2 UFCG", layout="centered")
st.title("GPT-2 de introduções da UFCG")
st.caption(
    "Modelo de 11,4M de parâmetros treinado do zero em 16 mil tokens de vocabulário. "
    "Gere uma continuação ou cole um texto para medir o BPB."
)

with st.sidebar:
    st.header("Checkpoint")
    pasta = st.text_input("Pasta dos checkpoints", value=pasta_inicial())
    arquivos = listar_checkpoints(pasta)
    if not arquivos:
        st.error(f"Nenhum arquivo .pt em {pasta}.")
        st.stop()

    checkpoint = st.selectbox("Arquivo", arquivos, format_func=lambda p: p.name)
    caminho_tokenizador = st.text_input(
        "Tokenizador (opcional)",
        value="",
        help="Deixe vazio para usar o tokenizer_16k do repositório.",
    )

    dispositivo, model, cfg, tokenizador, estado = carregar(
        str(checkpoint), caminho_tokenizador or None
    )

    if tokenizador.n_vocab != cfg.model.vocab_size:
        st.error(
            f"O tokenizador tem {tokenizador.n_vocab} tokens e o modelo espera "
            f"{cfg.model.vocab_size}. Informe o tokenizador usado no treino no "
            "campo acima."
        )
        st.stop()

    st.divider()
    st.write(f"**Experimento:** {cfg.run.name}")
    st.write(f"**Passos:** {int(estado['passo'])}")
    st.write(f"**Parâmetros:** {model.contar_parametros():,}".replace(",", "."))
    st.write(f"**Contexto:** {cfg.data.context_length} tokens")
    st.write(f"**Dispositivo:** {dispositivo.type.upper()}")
    st.write(f"**Vocabulário:** {tokenizador.n_vocab:,}".replace(",", "."))

aba_gerar, aba_bpb = st.tabs(["Gerar texto", "BPB de um texto"])

with aba_gerar:
    escolha = st.selectbox("Prompt", [*PROMPTS_DO_ENUNCIADO, "Outro"])
    prompt = escolha if escolha != "Outro" else st.text_input("Prompt livre", value="")

    colunas = st.columns(2)
    with colunas[0]:
        temperatura = st.slider(
            "Temperatura",
            0.0,
            1.5,
            0.8,
            0.05,
            help="0 é decodificação gulosa: sempre o token mais provável. Acima de 1 a distribuição achata.",
        )
        top_k = st.slider("Top-k", 0, 100, 50, help="0 desliga o corte.")
    with colunas[1]:
        top_p = st.slider("Top-p", 0.5, 1.0, 0.95, 0.01, help="1,0 desliga o corte.")
        max_tokens = st.slider("Tokens novos", 10, 300, 100, 10)
    semente = st.number_input("Semente", min_value=0, value=123, step=1)

    if st.button("Gerar", type="primary", disabled=not prompt):
        set_seed(int(semente), deterministic=False)
        inicio = time.perf_counter()
        texto = gerar(
            model,
            tokenizador,
            prompt,
            max_new_tokens=int(max_tokens),
            temperature=float(temperatura),
            top_k=int(top_k),
            top_p=float(top_p),
        )
        st.session_state["geracao"] = {
            "texto": texto,
            "segundos": time.perf_counter() - inicio,
            "config": f"T={temperatura}, top-k={top_k}, top-p={top_p}, semente={semente}",
        }

    geracao = st.session_state.get("geracao")
    if geracao:
        st.caption(f"{geracao['config']} · {geracao['segundos']:.2f} s")
        st.text_area("Resultado", geracao["texto"], height=260)

with aba_bpb:
    st.write(
        "O BPB é a perda em bits por byte: divide a soma das perdas em nats por "
        "`ln 2 x bytes`. É comparável entre tokenizadores e é a métrica do relatório. "
        "Cada janela tem o contexto de treino, e a cauda que não completa uma janela "
        "fica de fora, como na validação."
    )
    texto = st.text_area(
        "Texto para medir",
        height=280,
        placeholder="Cole aqui um texto do mesmo gênero do corpus: introduções de trabalhos.",
    )
    formato = st.radio(
        "Formato",
        ["auto", "corrido", "linhas"],
        horizontal=True,
        help=(
            "auto usa linhas quando o texto tem o marcador <|endoftext|> e corrido "
            "quando não tem. linhas trata cada documento separadamente, como no corpus."
        ),
    )

    if st.button("Calcular BPB", type="primary", disabled=not texto.strip()):
        ids = texto_para_ids(tokenizador, texto, formato)
        try:
            bpb, perda, ppl, n_tokens, n_bytes = bpb_de_ids(
                model, cfg, dispositivo, tokenizador, ids, num_workers=0
            )
        except ValueError as erro:
            st.warning(str(erro))
        else:
            colunas = st.columns(4)
            colunas[0].metric("BPB", f"{bpb:.4f}")
            colunas[1].metric("Loss", f"{perda:.4f}")
            colunas[2].metric("Perplexidade", f"{ppl:.2f}")
            colunas[3].metric("Bytes avaliados", f"{n_bytes:,}".replace(",", "."))
            st.caption(
                f"{n_tokens:,} tokens avaliados de {len(ids):,} no texto, "
                f"em janelas de {cfg.data.context_length}.".replace(",", ".")
            )
