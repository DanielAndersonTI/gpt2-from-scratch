"""Avaliação final: perda, perplexidade e bits por byte.

A perda em nats por token não é comparável entre modelos que usam tokenizadores
diferentes, porque um token pode cobrir mais ou menos texto. Bits por byte
resolve isso: divide a perda total pelo tamanho do texto em bytes.

    BPB = soma das perdas (nats) / (ln 2 x número de bytes)

A contagem de bytes segue a mesma regra do notebook do professor: cada token do
vocabulário é decodificado e medido em UTF-8, e o `<|endoftext|>` conta como um
byte, porque substitui a quebra de linha entre documentos. O teste
`test_bits_por_byte_igual_ao_notebook` confere a igualdade com a função dele.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F

from src.config import config_from_dict
from src.data import (
    EOT,
    SEP,
    criar_dataloader,
    localizar_corpus,
    localizar_tokenizador,
    preparar,
    TokenizadorUFCG,
)
from src.logging_utils import utc_now
from src.model import GPTModel


def bytes_por_token(tokenizer: TokenizadorUFCG) -> torch.Tensor:
    """Bytes UTF-8 de cada id do vocabulário.

    Um token decodificado pode virar mais de um caractere e cada caractere pode
    ocupar mais de um byte, então o tamanho é medido no texto decodificado, não
    no id.
    """
    tamanhos = [len(tokenizer.decode([i]).encode("utf-8")) for i in range(tokenizer.n_vocab)]
    tamanhos[tokenizer.eot_id] = 1  # o separador substitui a quebra de linha
    return torch.tensor(tamanhos, dtype=torch.int64)


@torch.no_grad()
def bits_por_byte(
    model: torch.nn.Module,
    loader,
    device: torch.device,
    tabela_bytes: torch.Tensor,
    max_lotes: int | None = None,
    usar_amp: bool = False,
) -> tuple[float, float, float, int, int]:
    """Devolve (bpb, perda, perplexidade, tokens avaliados, bytes avaliados).

    A perda é somada com `reduction="sum"`, porque o denominador do BPB é a
    soma de bytes, não a média por lote. Os últimos tokens que não completam
    uma janela ficam de fora, e os bytes são contados só para os alvos
    avaliados.
    """
    model.eval()
    # A tabela de bytes vai para o mesmo dispositivo do lote. Sem isso, o
    # indexamento `tabela_bytes[y]` falha na GPU, porque `y` está na placa e a
    # tabela na memória principal.
    tabela_bytes = tabela_bytes.to(device)
    soma_loss, soma_bytes, n_tokens = 0.0, 0, 0

    for k, (x, y) in enumerate(loader):
        if max_lotes is not None and k >= max_lotes:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=usar_amp):
            logits = model(x)
            perda = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="sum")
        soma_loss += perda.item()
        soma_bytes += int(tabela_bytes[y].sum().item())
        n_tokens += y.numel()

    if n_tokens == 0:
        raise ValueError("nenhum token avaliado")

    perda_media = soma_loss / n_tokens
    return (
        soma_loss / (math.log(2) * soma_bytes),
        perda_media,
        math.exp(perda_media),
        n_tokens,
        soma_bytes,
    )


def carregar_checkpoint(
    caminho: str | Path, device: torch.device
) -> tuple[torch.nn.Module, object, dict]:
    """Reconstrói o modelo a partir do checkpoint e devolve o estado cru.

    A configuração inteira viaja dentro do checkpoint. É o que permite avaliar
    um modelo treinado semanas antes sem lembrar em que arquivo ele foi
    definido. O dicionário cru serve para ler o passo sem carregar o arquivo
    duas vezes.
    """
    estado = torch.load(caminho, map_location="cpu", weights_only=False)
    cfg = config_from_dict(estado["config"])
    model = GPTModel(cfg.model, sdpa=cfg.training.sdpa)
    model.load_state_dict(estado["modelo"])
    model.to(device)
    model.eval()
    return model, cfg, estado


def carregar_modelo(caminho: str | Path, device: torch.device) -> tuple[torch.nn.Module, object]:
    """Reconstrói o modelo a partir do checkpoint, sem precisar do YAML."""
    model, cfg, _ = carregar_checkpoint(caminho, device)
    return model, cfg


def _preparar_avaliacao(
    caminho_checkpoint: str | Path,
    device: str,
    work_dir: str | Path | None,
    caminho_tokenizador: str | Path | None = None,
):
    """Dispositivo, modelo, configuração, tokenizador e estado do checkpoint.

    `work_dir` tem precedência sobre o do checkpoint. É o que permite avaliar no
    computador local um modelo treinado no Drive do Colab, que grava o caminho
    `/content/drive/...` dentro do checkpoint.

    Sem corpus na máquina, o tokenizador vem de `tokenizer_16k/` do repositório,
    ou do caminho passado em `caminho_tokenizador`.
    """
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dispositivo = torch.device(device)
    model, cfg, estado = carregar_checkpoint(caminho_checkpoint, dispositivo)
    if work_dir is not None:
        cfg = replace(cfg, run=replace(cfg.run, work_dir=str(work_dir)))
    tokenizer = TokenizadorUFCG(localizar_tokenizador(cfg.run.work_dir, caminho_tokenizador))
    return dispositivo, model, cfg, tokenizer, estado


def texto_para_ids(
    tokenizer: TokenizadorUFCG, texto: str, formato: str = "auto"
) -> list[int]:
    """Ids de um texto externo, no formato em que o corpus foi tokenizado.

    `auto` escolhe sozinho: se o arquivo tem o marcador `<|endoftext|>` entre
    documentos, usa `linhas`; se não tem, lê corrido. O professor pode entregar
    o teste nos dois formatos, e o padrão não deve depender de adivinhação.

    `corrido` lê o arquivo como veio. `linhas` reproduz a codificação do corpus:
    separa os documentos pelo marcador quando ele existe e, quando não existe,
    trata cada linha como um documento. Cada documento é codificado
    separadamente e recebe o `<|endoftext|>` no fim, como em `pre_tokenizar`, e
    as linhas que são só o marcador são descartadas. Codificar o arquivo inteiro
    de uma vez deixaria o BPE fundir caracteres entre o fim de um documento e o
    começo do outro, e o número sairia diferente do da validação. O texto de
    cada documento é preservado, com os espaços, porque eles contam bytes.
    """
    if formato == "auto":
        formato = "linhas" if SEP in texto else "corrido"

    if formato == "linhas":
        if SEP in texto:
            documentos = [doc for doc in texto.split(SEP) if doc.strip()]
        else:
            documentos = [
                linha for linha in texto.splitlines() if linha.strip() and linha.strip() != EOT
            ]
        ids: list[int] = []
        for documento in documentos:
            ids.extend(tokenizer.encode(documento))
            ids.append(tokenizer.eot_id)
        return ids
    return tokenizer.encode(texto)


def bpb_de_ids(
    model: torch.nn.Module,
    cfg,
    dispositivo: torch.device,
    tokenizer: TokenizadorUFCG,
    ids: list[int],
    max_lotes: int | None = None,
    num_workers: int | None = None,
    lote: int | None = None,
) -> tuple[float, float, float, int, int]:
    """BPB de uma sequência de ids, em janelas do contexto de treino.

    É a mesma conta da validação, e por isso serve tanto ao arquivo externo
    quanto à interface: os números saem comparáveis aos do relatório.

    `num_workers` sobrepõe o da configuração. A interface passa zero, porque o
    Streamlit roda o script numa thread e, no Windows, os processos do
    DataLoader não conseguem ser criados a partir dela.

    `lote` sobrepõe o lote da configuração. Em CPU o padrão cai para 16 janelas,
    porque os logits de um lote de 128 por 256 tokens por 16 mil de vocabulário
    ocupam 2,1 GB em `float32`: é memória demais para um notebook, que engasga
    com a página aberta e uma avaliação ao mesmo tempo. O resultado não muda,
    porque a soma da perda é por token e não por lote.
    """
    contexto = cfg.data.context_length
    if len(ids) <= contexto:
        raise ValueError(
            f"a sequência tem {len(ids)} tokens, insuficiente para uma janela de "
            f"{contexto}; a primeira janela precisa de {contexto + 1}"
        )

    if lote is None:
        lote = cfg.data.batch_size
        if dispositivo.type == "cpu":
            lote = min(lote, 16)

    loader = criar_dataloader(
        ids,
        batch_size=lote,
        max_length=contexto,
        stride=cfg.data.stride,
        shuffle=False,
        drop_last=False,
        num_workers=cfg.data.num_workers if num_workers is None else num_workers,
        seed=cfg.run.seed,
    )

    return bits_por_byte(model, loader, dispositivo, bytes_por_token(tokenizer), max_lotes)


def avaliar_checkpoint(
    caminho_checkpoint: str | Path,
    split: str = "val",
    device: str = "auto",
    max_lotes: int | None = None,
    saida: str | Path | None = None,
    work_dir: str | Path | None = None,
    caminho_tokenizador: str | Path | None = None,
) -> dict:
    """Calcula os números finais da partição e, se pedido, grava um JSON."""
    dispositivo, model, cfg, tokenizer, estado = _preparar_avaliacao(
        caminho_checkpoint, device, work_dir, caminho_tokenizador
    )
    corpus = localizar_corpus(cfg.run.work_dir)
    ids = preparar(split, corpus, tokenizer, cfg.abspath(cfg.data.preprocessed_dir)).ids

    bpb, perda, ppl, n_tokens, n_bytes = bpb_de_ids(
        model, cfg, dispositivo, tokenizer, ids, max_lotes
    )

    resultado = {
        "experimento": cfg.run.name,
        "split": split,
        "checkpoint": str(caminho_checkpoint),
        "passos_treinados": int(estado["passo"]),
        "parametros": model.contar_parametros(),
        "parametros_ativos": model.contar_parametros_ativos(),
        "loss": perda,
        "perplexidade": ppl,
        "bpb": bpb,
        "tokens_avaliados": n_tokens,
        "bytes_avaliados": n_bytes,
        "horario": utc_now(),
    }

    if saida is not None:
        destino = Path(saida)
        destino.parent.mkdir(parents=True, exist_ok=True)
        destino.write_text(json.dumps(resultado, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(resultado, indent=2, ensure_ascii=False))
    return resultado


def avaliar_texto(
    caminho_texto: str | Path,
    caminho_checkpoint: str | Path,
    device: str = "auto",
    max_lotes: int | None = None,
    saida: str | Path | None = None,
    work_dir: str | Path | None = None,
    caminho_tokenizador: str | Path | None = None,
    formato: str = "auto",
) -> dict:
    """BPB de um arquivo de texto externo, no mesmo critério da validação.

    O arquivo é lido como UTF-8 e tokenizado com o tokenizador do checkpoint,
    para que o número seja comparável ao do relatório. As janelas têm o tamanho
    do contexto de treino e não se sobrepõem, e a conta é a mesma função
    `bits_por_byte` usada na validação.

    O denominador são os bytes dos tokens avaliados, e não os do arquivo
    inteiro: a cauda que não completa uma janela fica de fora, como na
    validação. Os dois totais vão no resultado, para a diferença ficar visível.
    """
    caminho_texto = Path(caminho_texto)
    texto = caminho_texto.read_text(encoding="utf-8")
    dispositivo, model, cfg, tokenizer, estado = _preparar_avaliacao(
        caminho_checkpoint, device, work_dir, caminho_tokenizador
    )

    ids = texto_para_ids(tokenizer, texto, formato)
    bpb, perda, ppl, n_tokens, n_bytes = bpb_de_ids(
        model, cfg, dispositivo, tokenizer, ids, max_lotes
    )

    resultado = {
        "experimento": cfg.run.name,
        "split": "texto",
        "arquivo": str(caminho_texto),
        "checkpoint": str(caminho_checkpoint),
        "formato": formato,
        "passos_treinados": int(estado["passo"]),
        "parametros": model.contar_parametros(),
        "parametros_ativos": model.contar_parametros_ativos(),
        "contexto": cfg.data.context_length,
        "tokens_no_arquivo": len(ids),
        "bytes_do_arquivo": len(texto.encode("utf-8")),
        "loss": perda,
        "perplexidade": ppl,
        "bpb": bpb,
        "tokens_avaliados": n_tokens,
        "bytes_avaliados": n_bytes,
        "horario": utc_now(),
    }

    if saida is not None:
        destino = Path(saida)
        destino.parent.mkdir(parents=True, exist_ok=True)
        destino.write_text(json.dumps(resultado, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(resultado, indent=2, ensure_ascii=False))
    return resultado


def main() -> None:
    p = argparse.ArgumentParser(
        description="Avalia um checkpoint: loss, perplexidade e BPB da validação ou de um arquivo."
    )
    p.add_argument("--checkpoint", required=True)
    p.add_argument(
        "--split",
        default=None,
        choices=["train", "val"],
        help="partição do corpus; o padrão é val",
    )
    p.add_argument(
        "--texto",
        default=None,
        help="arquivo de texto externo, por exemplo o teste liberado depois do prazo",
    )
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--max-lotes", type=int, default=None)
    p.add_argument(
        "--work-dir",
        default=None,
        help="sobrepõe o diretório de trabalho gravado no checkpoint",
    )
    p.add_argument(
        "--tokenizer",
        default=None,
        help=(
            "caminho do tokenizer.json; por padrão usa o do corpus e, se ele não "
            "existir, o tokenizer_16k do repositório"
        ),
    )
    p.add_argument(
        "--formato",
        default="auto",
        choices=["auto", "corrido", "linhas"],
        help=(
            "com --texto: auto usa linhas quando há marcador <|endoftext|> no "
            "arquivo e corrido quando não há; linhas trata cada documento "
            "separadamente e insere o marcador, como no corpus"
        ),
    )
    p.add_argument("--saida", default=None, help="caminho do JSON de resultado")
    args = p.parse_args()

    if args.texto and args.split:
        p.error("use --texto ou --split, não os dois")
    if args.formato != "auto" and not args.texto:
        p.error("--formato só vale com --texto")
    if args.texto:
        avaliar_texto(
            args.texto,
            args.checkpoint,
            device=args.device,
            max_lotes=args.max_lotes,
            saida=args.saida,
            work_dir=args.work_dir,
            caminho_tokenizador=args.tokenizer,
            formato=args.formato,
        )
        return

    avaliar_checkpoint(
        args.checkpoint,
        split=args.split or "val",
        device=args.device,
        max_lotes=args.max_lotes,
        saida=args.saida,
        work_dir=args.work_dir,
        caminho_tokenizador=args.tokenizer,
    )


if __name__ == "__main__":
    main()
