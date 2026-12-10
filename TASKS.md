# Tarefas — GPT-2 do zero em português (pós-graduação)

Atualizado em 2026-12-10. Progresso: 44 de 53 concluídas. Faltam 7 da construção. T49 foi cancelada pelo professor e T53 fica para o dia da apresentação. Prazo final: 14 de dezembro de 2026, 23:59.

Marcas: `[ ]` pendente, `[~]` em andamento, `[x]` feito, `[!]` bloqueado, `[–]` fora da construção. A ordem é a de execução, e cada tarefa só começa quando a anterior fecha. O tempo de GPU aparece marcado; o restante é trabalho de escrita, teste e revisão.

Total: 48 a 51 h de trabalho e cerca de 3 h 40 de GPU.

## Fase 0 — Fundação (2 h 10)

| ID | Tarefa | Entregável | Tempo | Status |
|---|---|---|---|---|
| T01 | Inicializar repositório git próprio e a estrutura de pastas (`src`, `configs`, `tests`, `logs`, `docs`) | repositório versionado dentro da pasta do projeto | 20 min | `[x]` |
| T02 | `.gitignore` para corpus, checkpoints, `*.npy` e `__pycache__` | dados nunca entram no git | 10 min | `[x]` |
| T03 | Schema de config YAML e loader com validação | um YAML por experimento, campos conferidos | 30 min | `[x]` |
| T04 | Sementes e determinismo em Python, NumPy, PyTorch e dataloader | mesma semente, mesma ordem de lotes | 20 min | `[x]` |
| T05 | Logger CSV com passo, loss de treino e validação, LR, tokens/s e memória de pico | `logs/*.csv` incremental | 30 min | `[x]` |
| T06 | README esqueleto com os comandos previstos e a seção de hash | README navegável desde o início | 20 min | `[x]` |

## Fase 1 — Dados (3 h 10)

| ID | Tarefa | Entregável | Tempo | Status |
|---|---|---|---|---|
| T07 | Validar o corpus e conferir as contagens do professor | 27.451.491 tokens de treino, 1.576.142 de validação | 20 min | `[x]` |
| T08 | Wrapper do tokenizador de 16k e fertilidade contra a referência (1,37) e contra o `tiktoken` gpt2 | tabela de fertilidade | 40 min | `[x]` |
| T09 | Pré-tokenização de treino e validação para `.npy` em `uint16` | ids em disco, reutilizáveis | 20 min | `[x]` |
| T10 | Offsets de documento e junção com metadados (`sigla_centro`) | cada janela sabe de que documento veio | 50 min | `[x]` |
| T11 | Dataset de janelas + teste de igualdade com o `GPTDatasetV1` do livro | janelas idênticas, verificado | 30 min | `[x]` |
| T12 | Dataloader reproduzível com semente por época e teste de retomada | parar e continuar sem repetir lote | 30 min | `[x]` |

## Fase 2 — Modelo (4 h 40)

| ID | Tarefa | Entregável | Tempo | Status |
|---|---|---|---|---|
| T13 | Portar o `GPTModel` do livro para `src/model.py`, com feed-forward e posição plugáveis | modelo dirigido por config | 2 h 30 | `[x]` |
| T14 | Testes de shape, de máscara causal e de fluxo de gradiente | `tests/` verde | 50 min | `[x]` |
| T15 | Conferir 11.414.016 parâmetros e loss inicial próxima de 9,68 | números do professor reproduzidos | 30 min | `[x]` |
| T16 | Geração simples com o modelo não treinado | sanidade do caminho de inferência | 30 min | `[x]` |

## Fase 3 — Treino (6 h 40)

| ID | Tarefa | Entregável | Tempo | Status |
|---|---|---|---|---|
| T17 | Loop do Apêndice D: warmup linear, cosine, clipping e AdamW com weight decay só nos pesos | loop final | 1 h 30 | `[x]` |
| T18 | Precisão mista fp16 com GradScaler | treino estável na T4 | 40 min | `[x]` |
| T19 | Atenção via `scaled_dot_product_attention` | FlashAttention acionado | 30 min | `[x]` |
| T20 | AdamW `fused` | otimizador em uma chamada | 20 min | `[x]` |
| T21 | `torch.compile` condicional por config | liga e desliga sem tocar no código | 30 min | `[x]` |
| T22 | Checkpoint completo (modelo, otimizador, scheduler, scaler, passo, época, lote) e retomada | continuidade bit a bit verificada | 1 h | `[x]` |
| T23 | Avaliação a cada 10% do treino e amostra de texto no log | curva e amostras no CSV | 40 min | `[x]` |
| T24 | Runner autônomo de sessão, com retomada automática e parada antes do limite | treino sobrevive a queda | 1 h | `[x]` |
| T25 | Teste de fumaça: 100 passos e conferência do log | pipeline validado ponta a ponta | 30 min | `[x]` |

## Fase 4 — Benchmark (2 h)

| ID | Tarefa | Entregável | Tempo | Status |
|---|---|---|---|---|
| T26 | Script de benchmark: 200 passos em cinco configurações, tokens/s e memória de pico | `benchmark.csv` | 1 h | `[x]` |
| T27 | Rodar o benchmark no Colab e montar a tabela antes e depois | tabela do artigo | 1 h, 35 min GPU | `[x]` |

## Fase 5 — E1 vanilla (1 h 20)

| ID | Tarefa | Entregável | Tempo | Status |
|---|---|---|---|---|
| T28 | Treinar o E1 completo, 27,4M tokens | checkpoint do baseline | 40 min GPU | `[x]` |
| T29 | BPB, perplexidade, três prompts e hash SHA-256 do checkpoint | números do E1 | 30 min | `[x]` |
| T30 | Commitar log, curva e hash | checkpoint rastreado | 10 min | `[x]` |

## Fase 6 — MoE (6 h 20)

| ID | Tarefa | Entregável | Tempo | Status |
|---|---|---|---|---|
| T31 | `src/moe.py`: roteador top-2, oito especialistas e loss auxiliar de 0,01 | camada MoE | 2 h | `[x]` |
| T32 | Testes: parâmetros ativos e totais da tabela, shapes e aux loss nula com roteamento uniforme | `tests/` verde | 50 min | `[x]` |
| T33 | Treinar E2 (h=512) e E3 (h=128) | dois checkpoints | 1 h, 1 h 45 GPU | `[x]` |
| T34 | Utilização por especialista e entropia do roteador ao longo do treino | gráfico de colapso | 1 h | `[x]` |
| T35 | Roteamento por tipo de token e por `sigla_centro` | tabela de especialização | 1 h | `[x]` |
| T36 | Figuras e tabela de análise do MoE | material do artigo | 30 min | `[x]` |

## Fase 7 — RoPE (4 h)

| ID | Tarefa | Entregável | Tempo | Status |
|---|---|---|---|---|
| T37 | `src/rope.py` e testes: norma preservada e produto interno dependente da distância | rotação verificada | 1 h 30 | `[x]` |
| T38 | Integrar RoPE em Q e K e treinar o E4 | checkpoint do E4 | 1 h, 40 min GPU | `[x]` |
| T39 | Extrapolação em 128, 256, 512 e 1024 com `src/extrapolacao.py` | resultado da modificação | 1 h 30 | `[x]` |

## Fase 8 — Avaliação e entrega técnica (4 h 30)

| ID | Tarefa | Entregável | Tempo | Status |
|---|---|---|---|---|
| T40 | `evaluate.py` com o mesmo BPB do professor e teste de igualdade contra a função do notebook | script que o professor roda na oral | 1 h | `[x]` |
| T41 | `generate.py` com temperatura, top-k e top-p | amostras dos três prompts | 1 h | `[x]` |
| T42 | README final: um comando por experimento, tabela de resultados e hashes | reprodutibilidade documentada | 1 h 30 | `[x]` |
| T43 | Rodar do zero em sessão limpa e conferir os números | entrega verificada | 1 h | `[ ]` |
| T51 | `--tokenizer` e `--formato linhas` no `evaluate.py`, `--tokenizer` no `generate.py` e queda para o `tokenizer_16k` do repositório | teste do professor roda sem o corpus | 1 h | `[x]` |
| T52 | `app.py` com geração e BPB no Streamlit | interface local para a arguição | 2 h | `[x]` |
| T53 | Ensaio do BPB sobre `val.txt` e sobre a outra máquina | dia da apresentação; fora da construção | 1 h | `[–]` |

## Fase 9 — Artigo e oral (12 a 16 h)

| ID | Tarefa | Entregável | Tempo | Status |
|---|---|---|---|---|
| T44 | Esqueleto do artigo com hipóteses explícitas antes dos resultados | estrutura aprovada | 1 h | `[ ]` |
| T45 | Método e desenho experimental | seção escrita | 2 h | `[ ]` |
| T46 | Resultados e figuras | seção escrita | 3 h | `[ ]` |
| T47 | Trabalhos relacionados, limitações e ameaças à validade | seção escrita | 2 h | `[ ]` |
| T48 | Revisão, checklist e compilação no modelo SBC | PDF de até 8 páginas | 2 h | `[ ]` |
| T49 | Slides de 10 minutos | cancelada pelo professor | 1 h 30 | `[–]` |
| T50 | Ensaio da oral com as perguntas da rubrica | defesa preparada | 1 h 30 | `[ ]` |

## Estimativa com automação

Tempo meu é o de escrever, comentar e testar o código. GPU é a sessão do Colab
que você inicia. Seu tempo é revisão, comando único e commit. O caminho crítico
não é o código: são as sessões de GPU, porque o Colab gratuito dá cerca de 3 a
4 h por dia e o total é de 3 h 40.

| Fase | Meu tempo | GPU | Seu tempo | Bloqueio |
|---|---|---|---|---|
| 0. Fundação | 25 min | 0 | 5 min | nenhum (feita) |
| 1. Dados | 60 a 90 min | 0 | 15 min | corpus e tokenizador locais |
| 2. Modelo | 60 a 90 min | 0 | 15 min | torch CPU instalado |
| 3. Treino | 90 a 120 min | 10 min de fumaça | 20 min | F2 |
| 4. Benchmark | 30 min | 35 min | 10 min | F3, sessão no Colab |
| 5. E1 vanilla | 20 min | 40 min | 10 min | F4 |
| 6. MoE | 90 a 120 min | 1 h 45 | 20 min | F5 |
| 7. RoPE | 60 a 90 min | 40 min | 15 min | F6 |
| 8. Avaliação e entrega | 90 min | 20 min | 20 min | F7 |
| 9. Artigo e oral | 6 a 8 h de redação | 0 | 6 a 8 h de revisão | F8 |

A estimativa supunha cerca de 11 mil tokens por segundo. A T4 mediu entre 82 e
110 mil, porque a configuração final usa precisão mista e a atenção pelo kernel
do PyTorch. Os quatro treinos que pediam 3 h 40 de GPU levaram 27 minutos no
total.

### Calendário real

| Data | Entrega |
|---|---|
| 20/11 | fases 1 a 7 fechadas, quatro treinos e benchmark concluídos |
| 22/11 | BPB, hashes, figuras e análise de utilização do MoE; relatório até a fase 7 |
| 27/11 | artigo completo para revisão |
| 03/12 | revisão do artigo e compilação no modelo SBC |
| 08/12 | slides e ensaio da oral |
| 12/12 | margem para imprevisto e revisão final |
| 14/12 | entrega |

## Protocolo de execução noturna

Os treinos rodam sem supervisão, em sessões iniciadas por você e retomadas por mim. O contrato é este.

1. Comando único: `python -m src.run_session --config configs/e1_vanilla.yaml --max-hours 3`.
2. Checkpoint a cada 500 passos em `WORK_DIR/checkpoints/`, no Drive, com modelo, otimizador, scheduler, scaler, passo, época e lote.
3. Ao iniciar, o runner lê o último checkpoint e continua. Nada recomeça do zero.
4. Log em CSV com `flush` a cada linha. Queda de sessão não perde registro.
5. O runner para sozinho antes do limite de tempo da sessão, para que o último checkpoint seja gravado.
6. Na manhã seguinte eu leio o log, reporto curva, tokens/s, BPB parcial e qualquer erro, e digo qual é o próximo comando.
7. Se a GPU cair antes do primeiro checkpoint, perdem-se no máximo 500 passos, cerca de quatro minutos.

## Relatório incremental

Cada fase fecha com a escrita da sua parte no `RELATORIO.md`, na voz acadêmica do Daniel. O relatório é a fonte do artigo final, não um documento paralelo: na fase 9 ele é reorganizado no formato SBC, com as hipóteses movidas para antes dos resultados.

| Fase | Seção do relatório |
|---|---|
| 0 | contexto, objetivos e decisões de engenharia |
| 1 | corpus, tokenizador e fertilidade |
| 2 | arquitetura e contagem de parâmetros |
| 3 | protocolo de treino e otimizações |
| 4 | custo computacional antes e depois |
| 5 | baseline: curvas, perplexidade e BPB |
| 6 | MoE: desenho, utilização e especialização |
| 7 | RoPE: desenho e extrapolação |
| 8 | reprodutibilidade e limitações |
| 9 | versão final do artigo |

Ao fechar cada fase, eu escrevo a seção, você revisa, e o registro abaixo recebe a data.

## Ambiente e acessos (verificado em 2026-11-19)

- Python 3.12 local, com PyTorch CPU instalado em 2026-11-20 para rodar os testes sem depender do Colab. Sem GPU.
- `tokenizers`, `numpy`, `pandas`, `pyarrow` e `matplotlib` já instalados.
- 18 GB livres em `C:`.
- O link do corpus no Drive do professor responde sem autenticação (HTTP 206, ZIP válido). O download funciona no Colab e localmente.
- O Colab não oferece acesso programático ao runtime gratuito. Não consigo iniciar sessão nem operar a GPU. O fluxo é: você inicia a sessão e roda o comando; eu preparo o notebook e os scripts, e analiso os logs que você trouxer para a pasta do projeto.

## Registro

- 2026-11-19: plano de execução e lista de tarefas criados. Nenhuma tarefa iniciada.
- 2026-11-19: notebook do professor renderizado em Markdown e reconstruído em `.ipynb` válido. Ambiente e acessos verificados. Regra do relatório incremental definida.
- 2026-11-19: T01, T02 e T06 concluídas. Repositório inicializado na pasta do projeto, ligado a `github.com/DanielAndersonTI/gpt2-from-scratch`. Estrutura criada, corpus fora do Git, README esqueleto escrito. A pasta foi excluída do repositório externo `I.T` em `.git/info/exclude`. Colab confirmado com T4 e PyTorch 2.14.1. Sincronização local do Drive ainda não visível no Explorer.
- 2026-11-19: T03, T04, T05 e T07 a T12 concluídas, T08 em andamento. `src/config.py`, `src/seeds.py`, `src/logging_utils.py` e `src/data.py` escritos; 64 testes passando em CPU. Pré-tokenização local conferida contra os números do professor: 20.722 documentos e 27.451.491 tokens no treino, 1.152 e 1.576.142 na validação, 107.232 janelas de 256 no treino. A ordem dos documentos no `.txt` foi verificada contra o `.parquet` documento a documento, o que autoriza a junção por índice. Fertilidade: 1,373 no treino e 1,374 na validação completa; o 1,42 do notebook vem de uma amostra de 200 mil caracteres, não da validação inteira.
- 2026-11-20: primeira sessão de GPU, no Colab com a T4, cerca de 80 min no total. T18 a T21, T27, T28, T33 e T38 concluídas. Os quatro treinos fecharam 837 passos e 27.426.816 tokens cada, em 5 a 7 minutos, entre 82 e 110 mil tokens por segundo. Loss de validação: E1 4,9430; E2 4,8955; E3 4,9256; E4 4,6977. Benchmark por variante (tokens/s e memória de pico): base 46.909 e 14.291 MB, amp 85.789 e 11.118 MB, sdpa 49.266 e 13.085 MB, fused 46.298 e 14.291 MB, compile 58.041 e 12.078 MB, todas 178.688 e 7.832 MB. O conjunto otimizado é 3,81 vezes mais rápido que a base e usa 45% menos memória. A variante base só caberia com `expandable_segments:True`: sem precisão mista, a matriz de logits de um lote de 128 por 256 tokens por 16.000 de vocabulário ocupa 2,1 GB.
- 2026-11-20: T13 a T17, T22 a T26, T31, T32, T37, T40 e T41 concluídas em CPU. `src/model.py`, `src/moe.py`, `src/rope.py`, `src/train.py`, `src/benchmark.py`, `src/evaluate.py`, `src/generate.py` e `src/run_session.py` escritos, com 110 testes passando em CPU. Contagem de parâmetros reproduzida nas quatro configurações: E1 11.414.016, E2 17.733.152 com 11.423.264 ativos, E3 11.429.408 com 9.847.328 ativos, E4 11.348.480. Os especialistas têm viés, o que explica os números. A retomada foi verificada bit a bit: interromper e continuar produz os mesmos pesos de um treino contínuo. A fumaça rodou 30 passos com loss de 9,60 para 8,83, e um treino de 4 passos com MoE conferiu o encadeamento da perda auxiliar. O benchmark foi separado do log de treino em `logs/benchmark.csv`.
- 2026-11-20: segunda sessão de GPU. O E4 foi retreinado do zero no Colab, porque o checkpoint da primeira sessão não chegou ao Drive; mesma semente, mesmo orçamento, 6 minutos. T34 e T35 concluídas: `src/analise_moe.py` mediu utilização top-1, entropia normalizada, despacho por token e por centro nas duas variantes. Utilização entre 0,092 e 0,159 por bloco nas duas, entropia entre 0,69 e 0,81, sem colapso. A especialização por token é forte mesmo com entropia alta: na E2, no bloco 0, a vírgula manda 0,082 do total de despachos para o especialista 0 e 0,0015 para o especialista 3. BPB de validação medido nos quatro: E1 1,4231, E2 1,4093, E3 1,4180, E4 1,3522, sobre 1.575.936 tokens e 7.884.234 bytes. As avaliações em CPU do E2 e do E3 conferiram com as da GPU até a sétima casa decimal.
- 2026-11-20: corrigida a ponderação da validação no laço de treino. `avaliar` fazia média das médias por lote, e o último lote da validação tem 12 janelas em 49, dez vezes o peso que os tokens dele representam. A média agora é por token, igual à de `evaluate.py`. Os CSVs em `logs/` foram gerados antes da correção e leem cerca de 0,008 nats acima do valor correto no ponto final; a diferença foi medida lote a lote (o último vale 5,3709 contra 4,9350 do resto). T43 regenera os CSVs com o código novo.
- 2026-11-20: `src/extrapolacao.py` escrito para a T39. As janelas têm passo igual ao contexto e o lote é limitado ao número de janelas, senão `drop_last` descarta tudo. A atenção manual ganhou máscara refeita quando a janela passa do contexto de treino; o caminho SDPA já funcionava, porque a causalidade vai no kernel. Dois testes novos: 64 tokens num modelo configurado para 32, nos dois caminhos de atenção, e o script recusando o modelo com posição aprendida com erro anotado em vez de queda.
- 2026-11-20: T39 concluída na GPU. Extrapolação medida com janelas do tamanho do contexto, sem sobreposição: 1.572.864 tokens e 7.870.583 bytes por linha. RoPE: loss 4,7033 em 128, 4,6883 em 256, 4,7053 em 512 e 4,7591 em 1024, ou 0,4% e 1,5% acima do valor de treino. O vanilla vai a 1,4248 em 128 e 1,4226 em 256, e recusa 512 com mensagem, porque o embedding posicional aprendido não tem linha além da 256. O RoPE, portanto, não ganha com a janela maior, já que não foi treinado nela, e também não quebra. Análise de roteamento regravada com `--saida`: `logs/e2_analise_moe.json` e `logs/e3_analise_moe.json`. Hash do E4: `3ae40e8c...28808a41`.
- 2026-11-20: T29 e T30 fechadas. O BPB do E1, a perplexidade, as três amostras e o hash já existiam; faltava só o registro. Os CSVs, as amostras e os JSONs de avaliação estão versionados em `logs/`.
- 2026-11-20: T36 concluída. `src/figuras_moe.py` lê os JSONs de roteamento e escreve três figuras em `figuras/`: mapa de calor da fatia por especialista e bloco, com escala divergente centrada em 12,5%; entropia normalizada por bloco nas duas variantes; e a repartição dos dez tokens mais frequentes no bloco 0, com cada linha normalizada. A tabela resumo sai em `tabelas/roteamento.tex`, para o artigo. As figuras usam a paleta categórica validada, azul para o E2 e laranja para o E3, e a quebra de linha aparece como o rótulo `quebra`, não como escape.
- 2026-12-02: correção de conformidade com o enunciado. Os quatro YAMLs de experimento tinham "No semiárido paraibano," como terceiro prompt fixo, e o enunciado pede "No contexto brasileiro,"; benchmark e fumaça mantêm os prompts próprios. `src/evaluate.py` ganhou `avaliar_texto` e a opção `--texto`, que mede o BPB de um arquivo externo com a mesma função `bits_por_byte` da validação, e o carregamento do checkpoint passou a ser único (`carregar_checkpoint`), sem reler o arquivo para pegar o passo. `src/generate.py` ganhou `--work-dir`, para rodar os checkpoints do Drive no computador local. Teste novo em `tests/test_evaluate.py`; 115 testes passam. As amostras finais do E1 e do E3 com o prompt corrigido estão em `logs/*_amostras_finais.jsonl`; as do E2 e do E4 dependem dos checkpoints, que só existem no Drive do Colab.
- 2026-12-02: E5 treinado e avaliado no Colab, 2511 passos e 82.280.448 tokens em 15 minutos, cerca de 100 mil tokens por segundo e 10.182 MB de pico. Validação: 5,6410 no passo 251, 4,7016 no 753, 4,3294 no 1506 e 4,0837 no 2510, ainda descendo, em ritmo decrescente. A avaliação final deu loss 4,0831, perplexidade 59,33 e BPB 1,1774, 17,3% abaixo do E1, sobre os mesmos 1.575.936 tokens e 7.884.234 bytes. Hash do checkpoint: `8426d24f...d46a31`. Os arquivos do E5 estão em `logs/`. As amostras finais do E2 e do E4 seguem pendentes: os checkpoints das duas variantes não estão no Drive, e `generate.py` falhou com arquivo ausente.
- 2026-12-02: E2 e E4 retreinados no Colab, porque os checkpoints de 20/11 se perderam no Drive; os registros daquela sessão mostram os dois arquivos gravados e lidos por avaliação e extrapolação às 23:50, então a perda é posterior. Antes do treino, `logs/e2_moe_h512.csv`, `logs/e2_moe_h512_amostras.jsonl` e os dois equivalentes do E4 foram movidos para `logs/arquivo_2026-11-20/` no Drive, porque o CSVLogger e o arquivo de amostras abrem em modo de acréscimo. Os dois treinos fecharam 837 passos e 27.426.816 tokens: E2 loss 4,8820 e BPB 1,4078, em 431 s e 10.819 MB de pico; E4 loss 4,6892 e BPB 1,3522, em 376 s e 10.180 MB. O E4 reproduziu o valor de 20/11 até a sexta casa; o E2 ficou 0,005 abaixo, provavelmente porque o `argmax` do top-2 troca um especialista com qualquer diferença numérica entre sessões. Amostras finais, roteamento do E2 (figuras e tabela regeradas) e extrapolação do E4 refeitos com os prompts corrigidos. Hashes novos: E2 `0015e4d5...0a030a9ac6`, E4 `bc7c8982...c79c73339c`.
- 2026-12-10: T51 e T52 concluídas. `src/data.py` ganhou `localizar_tokenizador`, que aceita um caminho explícito, procura o tokenizador do corpus e, se não houver corpus, usa o `tokenizer_16k/` versionado; o `evaluate.py` e o `generate.py` passaram a usá-lo, com as opções `--tokenizer` e, no `evaluate.py`, `--formato linhas`, que trata cada linha como documento e insere `<|endoftext|>`, e descarta as linhas que são só o marcador. `bpb_de_ids` e `texto_para_ids` concentram a conta, para a CLI e a interface não divergirem. Ensaio de portabilidade: o E5 avaliado sobre os 300 primeiros documentos de `val.txt`, sem `--work-dir` e sem corpus na máquina, deu BPB 1,2282 sobre 493.242 tokens e 2.500.013 bytes. É um recorte dos primeiros documentos, não a validação estratificada, então não se compara ao 1,1774; o que ele confirma é o caminho, do checkpoint ao número. `app.py` escrito com duas abas, geração e BPB, testado com o AppTest do Streamlit: geração de 10 tokens no E1 e BPB 1,7453 sobre 11.733 caracteres. O DataLoader da interface roda com `num_workers=0`, porque o Streamlit executa o script numa thread e, no Windows, os processos do DataLoader não sobem a partir dela. O hash do E1 no README foi corrigido para o do arquivo entregue, `b05d2d28...b77982449`; o arquivo foi regravado em 26/11 por uma sessão que retomou o treino terminado, sem novo passo, e a nota no README explica os 64 bytes de diferença. 120 testes passam.
- 2026-12-10: conferência do E1 e ajuste de memória. A avaliação do checkpoint entregue do E1, em CPU, devolveu loss 4,9350, perplexidade 139,07 e BPB 1,4231 sobre 1.575.936 tokens e 7.884.234 bytes, idênticos à tabela do README, o que confirma que a regravação de 26/11 não mudou os pesos. A primeira tentativa travou o VS Code: com o lote da configuração, 128 janelas de 256 tokens e vocabulário de 16 mil, os logits de um lote ocupam 2,1 GB em `float32`. `bpb_de_ids` passou a limitar o lote a 16 em CPU, e o pico caiu para 750 MB. A interface foi retestada depois disso e devolveu os mesmos números. A suíte completa fecha em 122 testes.
- 2026-12-10: `app.py` refeito como tela de conversa, no lugar das duas abas. As mensagens vão para `st.chat_message` e o campo de envio para `st.chat_input`; o painel de configurações e a medição de BPB passaram a ser diálogos, abertos pelos botões do topo. O estado dos widgets do diálogo usa chaves `form_*` e é copiado para a configuração persistida só no botão Aplicar, porque o Streamlit apaga o estado de widget que sai da tela e os ajustes se perdiam ao fechar o painel. O cache de checkpoint guarda dois modelos, e não cinco, para não ocupar 750 MB ao trocar de variante. O AppTest confirma geração, a persistência da temperatura ao reabrir o painel e BPB 1,5055 sobre 20 mil caracteres de `amostra.txt` no E1; os 122 testes seguem passando. A paleta é a da página institucional da UFCG, azul `#2864AE`, amarelo `#FABD10` e laranja `#EF5E25`, já que não há manual de marca do Virtus publicado, e o texto da interface foi traduzido para o inglês. O primeiro teste no navegador mostrou os botões e o campo de escrita pretos com rótulo escuro: o Streamlit seguia o modo escuro do navegador, e o CSS não mudava as cores dos componentes. `.streamlit/config.toml` fixa o tema claro, as cores da UFCG e a barra mínima, e o CSS passou a esconder a barra do Streamlit, o botão de publicação e o indicador de execução, além de estilizar botões, campo de escrita e o balão do usuário. O AppTest roda de novo com os rótulos em inglês.
- 2026-12-10: T08 concluída. A fertilidade foi medida nos 1.152 documentos da validação, 1.146.783 palavras e 7.882.391 bytes, com cada documento codificado separadamente e sem marcadores especiais. O BPE de 16k precisa de 1.574.990 tokens, ou 1,373 token por palavra, contra 2.785.704 tokens do tokenizador do GPT-2, ou 2,429 por palavra: 43,5% menos tokens para o mesmo texto. O GPT-2 foi medido com `tiktoken.get_encoding("gpt2")` e `encode_ordinary`. A tabela ficou em `docs/corpus-readme.md`, seção de fertilidade, e o README cita o resultado. O 1,373 confere com o 1,37 registrado no treino.
- 2026-12-10: T42 concluída. O README foi revisado nos cinco pontos que faltavam: a fase de dados deixou de dizer que a comparação com o `tiktoken` estava pendente, a fase de avaliação passou a dizer cinco BPB e não quatro, e a seção de experimentos ganhou a fertilidade contra o tokenizador do GPT-2, apontando para `docs/corpus-readme.md`. Os comandos de reprodução, a tabela de resultados, os hashes e a seção da interface já estavam fechados.
