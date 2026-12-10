"""Testes da avaliação.

O que está sendo garantido: a conta de bits por byte é a mesma do notebook do
professor, byte a byte, o avaliador reconstrói o modelo a partir do checkpoint
sem depender do YAML, e a avaliação de arquivo externo usa o mesmo critério.
"""

from __future__ import annotations

import json
import math

import pytest
import torch
import torch.nn.functional as F

from apoio import config_sintetica
from src.data import (
    TOKENIZADOR_DO_REPOSITORIO,
    criar_dataloader,
    localizar_corpus,
    preparar,
    TokenizadorUFCG,
)
from src.evaluate import (
    avaliar_checkpoint,
    avaliar_texto,
    bits_por_byte,
    bytes_por_token,
    texto_para_ids,
)
from src.model import GPTModel
from src.seeds import set_seed
from src.train import treinar


@torch.no_grad()
def bits_por_byte_do_notebook(model, loader, tabela, max_lotes=None):
    """Cópia da função do notebook do professor, para comparação."""
    model.eval()
    soma_loss, soma_bytes = 0.0, 0
    for k, (xb, yb) in enumerate(loader):
        if max_lotes is not None and k >= max_lotes:
            break
        logits = model(xb)
        soma_loss += F.cross_entropy(
            logits.flatten(0, 1), yb.flatten(), reduction="sum"
        ).item()
        soma_bytes += tabela[yb].sum().item()
    model.train()
    return soma_loss / (math.log(2) * soma_bytes)


def _cenario(raiz, vocab):
    cfg = config_sintetica(raiz, vocab, max_steps=4)
    corpus = localizar_corpus(cfg.run.work_dir)
    tokenizer = TokenizadorUFCG(corpus.tokenizer)
    ids = preparar("val", corpus, tokenizer, cfg.abspath(cfg.data.preprocessed_dir)).ids
    loader = criar_dataloader(
        ids,
        batch_size=cfg.data.batch_size,
        max_length=cfg.data.context_length,
        stride=cfg.data.stride,
        shuffle=False,
        drop_last=False,
        num_workers=0,
        seed=cfg.run.seed,
    )
    set_seed(cfg.run.seed)
    model = GPTModel(cfg.model)
    model.eval()
    return cfg, tokenizer, loader, model


def test_bits_por_byte_igual_ao_notebook(projeto_sintetico):
    raiz, vocab = projeto_sintetico
    cfg, tokenizer, loader, model = _cenario(raiz, vocab)
    tabela = bytes_por_token(tokenizer)

    esperado = bits_por_byte_do_notebook(model, loader, tabela, max_lotes=3)
    obtido, perda, ppl, n_tokens, n_bytes = bits_por_byte(
        model, loader, torch.device("cpu"), tabela, max_lotes=3
    )

    assert obtido == pytest.approx(esperado, rel=1e-12)
    assert perda > 0 and ppl > 1
    assert n_tokens > 0 and n_bytes >= n_tokens  # todo token tem ao menos 1 byte


def test_eot_conta_como_um_byte(projeto_sintetico):
    _, vocab = projeto_sintetico
    corpus = localizar_corpus(projeto_sintetico[0])
    tokenizer = TokenizadorUFCG(corpus.tokenizer)
    tabela = bytes_por_token(tokenizer)
    assert int(tabela[tokenizer.eot_id]) == 1
    assert (tabela > 0).all()


def test_avaliar_checkpoint_reconstroi_e_grava_json(projeto_sintetico, tmp_path):
    raiz, vocab = projeto_sintetico
    cfg = config_sintetica(raiz, vocab, max_steps=4)

    resumo = treinar(cfg, log_every=2)
    saida = tmp_path / "avaliacao.json"

    resultado = avaliar_checkpoint(
        resumo["checkpoint"], split="val", device="cpu", max_lotes=2, saida=saida
    )

    assert resultado["experimento"] == "teste"
    assert resultado["passos_treinados"] == 4
    assert resultado["parametros"] > 0
    assert 0 < resultado["bpb"] < 100
    assert json.loads(saida.read_text(encoding="utf-8"))["bpb"] == resultado["bpb"]


def test_avaliar_texto_mede_arquivo_externo(projeto_sintetico, tmp_path):
    """O arquivo externo passa pelo mesmo `bits_por_byte` da validação."""
    raiz, vocab = projeto_sintetico
    cfg = config_sintetica(raiz, vocab, max_steps=4)
    resumo = treinar(cfg, log_every=2)

    corpus = localizar_corpus(cfg.run.work_dir)
    tokenizer = TokenizadorUFCG(corpus.tokenizer)
    ids = preparar("val", corpus, tokenizer, cfg.abspath(cfg.data.preprocessed_dir)).ids
    arquivo = tmp_path / "texto.txt"
    arquivo.write_text(
        tokenizer.decode(ids[: 3 * cfg.data.context_length]), encoding="utf-8"
    )

    resultado = avaliar_texto(arquivo, resumo["checkpoint"], device="cpu")

    assert resultado["split"] == "texto"
    assert resultado["experimento"] == "teste"
    assert resultado["contexto"] == cfg.data.context_length
    assert resultado["tokens_no_arquivo"] > cfg.data.context_length
    assert 0 < resultado["bpb"] < 100
    # A cauda que não completa uma janela fica de fora, como na validação.
    assert resultado["tokens_avaliados"] <= resultado["tokens_no_arquivo"]
    assert resultado["bytes_avaliados"] <= resultado["bytes_do_arquivo"]

    curto = tmp_path / "curto.txt"
    curto.write_text(tokenizer.decode(ids[:3]), encoding="utf-8")
    with pytest.raises(ValueError, match="insuficiente"):
        avaliar_texto(curto, resumo["checkpoint"], device="cpu")


def test_texto_para_ids_linhas_põe_um_separador_entre_documentos(projeto_sintetico):
    """O formato `linhas` reproduz a codificação do corpus, com eot no lugar da quebra."""
    raiz, vocab = projeto_sintetico
    corpus = localizar_corpus(config_sintetica(raiz, vocab, max_steps=1).run.work_dir)
    tokenizer = TokenizadorUFCG(corpus.tokenizer)

    texto = "primeiro documento\nsegundo documento\n"
    esperado = (
        tokenizer.encode("primeiro documento")
        + [tokenizer.eot_id]
        + tokenizer.encode("segundo documento")
        + [tokenizer.eot_id]
    )

    assert texto_para_ids(tokenizer, texto, "linhas") == esperado
    assert texto_para_ids(tokenizer, texto, "corrido") == tokenizer.encode(texto)

    # Arquivo no formato do corpus, com a linha do marcador entre documentos.
    com_marcador = "primeiro documento\n<|endoftext|>\nsegundo documento\n"
    assert texto_para_ids(tokenizer, com_marcador, "linhas") == esperado

    # Documento de várias linhas não é partido: só o marcador separa.
    multilinha = "primeiro\ndocumento\n<|endoftext|>\nsegundo"
    esperado_multilinha = (
        tokenizer.encode("primeiro\ndocumento")
        + [tokenizer.eot_id]
        + tokenizer.encode("segundo")
        + [tokenizer.eot_id]
    )
    assert texto_para_ids(tokenizer, multilinha, "linhas") == esperado_multilinha


def test_formato_auto_escolhe_pelo_marcador():
    """Sem marcador, lê corrido; com marcador, aplica a codificação do corpus."""
    tokenizer = TokenizadorUFCG(TOKENIZADOR_DO_REPOSITORIO)

    sem_marcador = "um texto qualquer\nem duas linhas"
    assert texto_para_ids(tokenizer, sem_marcador, "auto") == tokenizer.encode(sem_marcador)

    com_marcador = "um documento\n<|endoftext|>\noutro documento"
    esperado = (
        tokenizer.encode("um documento")
        + [tokenizer.eot_id]
        + tokenizer.encode("outro documento")
        + [tokenizer.eot_id]
    )
    assert texto_para_ids(tokenizer, com_marcador, "auto") == esperado


def test_texto_para_ids_linhas_reproduz_a_validacao(projeto_sintetico):
    """A codificação do `val.txt` pelo formato `linhas` é idêntica à do `.npy`."""
    raiz, vocab = projeto_sintetico
    cfg = config_sintetica(raiz, vocab, max_steps=1)
    corpus = localizar_corpus(cfg.run.work_dir)
    tokenizer = TokenizadorUFCG(corpus.tokenizer)
    ids = preparar("val", corpus, tokenizer, cfg.abspath(cfg.data.preprocessed_dir)).ids
    texto = corpus.val_txt.read_text(encoding="utf-8")

    assert texto_para_ids(tokenizer, texto, "linhas") == ids.tolist()


def test_avaliar_texto_aceita_tokenizador_explicito(projeto_sintetico, tmp_path):
    """O caminho do tokenizador pode vir de fora, sem depender de onde está o corpus."""
    raiz, vocab = projeto_sintetico
    cfg = config_sintetica(raiz, vocab, max_steps=4)
    resumo = treinar(cfg, log_every=2)
    corpus = localizar_corpus(cfg.run.work_dir)
    tokenizer = TokenizadorUFCG(corpus.tokenizer)
    ids = preparar("val", corpus, tokenizer, cfg.abspath(cfg.data.preprocessed_dir)).ids
    arquivo = tmp_path / "texto.txt"
    arquivo.write_text(
        tokenizer.decode(ids[: 3 * cfg.data.context_length]), encoding="utf-8"
    )

    resultado = avaliar_texto(
        arquivo, resumo["checkpoint"], device="cpu", caminho_tokenizador=corpus.tokenizer
    )

    assert 0 < resultado["bpb"] < 100

    with pytest.raises(FileNotFoundError, match="não encontrado"):
        avaliar_texto(
            arquivo,
            resumo["checkpoint"],
            device="cpu",
            caminho_tokenizador=tmp_path / "ausente.json",
        )
