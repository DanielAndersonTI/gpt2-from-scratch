# GPT-2 do zero em português: vanilla, Mixture of Experts e RoPE

Trabalho final da disciplina de Large Language Models da UFCG, trilha de
pós-graduação, individual. Um GPT-2 é treinado do zero no corpus de introduções
de trabalhos acadêmicos da UFCG, e quatro treinos são comparados sob o mesmo
orçamento de tokens: o vanilla, duas variantes de Mixture of Experts e uma
variante com RoPE. Um quinto treino repete o vanilla com três épocas, para
medir quanto do ganho ainda vem só de mais tokens.

Entrega: 14 de dezembro de 2026, 23:59.

## Estado

| Fase | Situação |
|---|---|
| 0. Fundação | concluída |
| 1. Dados | concluída, com a fertilidade comparada ao `tiktoken` |
| 2. Modelo | concluída |
| 3. Treino | concluída; as quatro otimizações medidas na T4 |
| 4. Benchmark | concluída |
| 5. E1 vanilla | concluída |
| 5b. E5, três épocas | treinado e avaliado |
| 6. MoE | duas variantes treinadas e analisadas |
| 7. RoPE | concluída, com a extrapolação de contexto |
| 8. Avaliação | os cinco BPB medidos e o roteamento analisado |
| 9. Artigo e oral | pendente |

O acompanhamento detalhado, tarefa por tarefa, está em [TASKS.md](TASKS.md). O
desenho experimental e os tempos estão em [PLANO.md](PLANO.md).

## Experimentos

E1 a E4 usam o tokenizador de referência de 16k, contexto de 256 tokens,
27,4M tokens de treino e semente 123, 837 passos cada, em 5 a 7 minutos na T4
do Colab. O E5 repete o E1 com 2511 passos, ou 82,3M tokens, cerca de três
épocas, em 15 minutos.

O tokenizador de 16k precisa de 1,373 token por palavra na validação, contra
2,429 do tokenizador do GPT-2 no mesmo texto, 43,5% menos tokens. A medição
está em [docs/corpus-readme.md](docs/corpus-readme.md).

| ID | Modelo | Parâmetros totais / ativos | Loss val | BPB val | Log |
|---|---|---|---|---|---|
| E1 | vanilla otimizado | 11,41M / 11,41M | 4,9350 | 1,4231 | `logs/e1_vanilla.csv` |
| E2 | MoE, 8 especialistas, top-2, h=512 | 17,73M / 11,42M | 4,8820 | 1,4078 | `logs/e2_moe_h512.csv` |
| E3 | MoE, 8 especialistas, top-2, h=128 | 11,43M / 9,85M | 4,9173 | 1,4180 | `logs/e3_moe_h128.csv` |
| E4 | RoPE | 11,35M / 11,35M | 4,6892 | 1,3522 | `logs/e4_rope.csv` |
| E5 | vanilla, três épocas | 11,41M / 11,41M | 4,0831 | 1,1774 | `logs/e5_vanilla_3ep.csv` |

A perda e o BPB são da partição de validação inteira, 1.575.936 tokens e
7.884.234 bytes, medidos por `src/evaluate.py` a partir do checkpoint final. Os
JSONs de cada avaliação estão em `logs/`. O RoPE reduz o BPB em 5,0% em relação
ao vanilla; as duas variantes de MoE ficam 1,1% e 0,4% abaixo, com menos
parâmetros ativos na segunda do que o vanilla tem.

O E5 não entra na comparação de arquitetura, porque viu três vezes mais tokens:
seu BPB fica 17,3% abaixo do E1. A curva de validação ainda desce no fim, de
4,0986 no passo 2259 para 4,0837 no 2510, então mais épocas continuariam
rendendo, em ritmo decrescente.

Os CSVs do E1 e do E3 leem cerca de 0,008 acima desta tabela. Foram gerados em
20/11, antes da correção do peso do último lote parcial na função de validação;
a tabela e os JSONs vêm de `evaluate.py`, que sempre ponderou por token. Os CSVs
do E2, do E4 e do E5, gerados com o código atual, fecham iguais à avaliação.

Os cinco treinos usam precisão mista com `GradScaler`, atenção por
`scaled_dot_product_attention` e AdamW fundido. O `torch.compile` está no
benchmark, onde o conjunto completo chega a 178.688 tokens/s contra 46.909 da
base, mas os YAMLs dos cinco experimentos ficam com `compile: false`, e os
treinos entregues rodaram sem ele. A diferença de treino com e sem compilação
não foi medida; o que está medido é o custo de cada variante em
`logs/benchmark.csv`, com 14.291 MB de pico na base e 7.832 MB no conjunto
completo, 45% menos memória.

## Extrapolação de contexto

O RoPE avalia além dos 256 tokens de treino sem ajuste fino, e o vanilla não
avalia. O mecanismo é o que muda: o embedding posicional aprendido tem uma
linha por posição vista no treino, e não existe linha 512; o RoPE gira Q e K
com um ângulo calculado a partir do índice da posição, que continua definido.

A perda do RoPE sobe pouco com a janela maior: 4,6883 em 256, 4,7053 em 512 e
4,7590 em 1024, ou 0,4% e 1,5% acima. O modelo não ganha com mais contexto,
porque nunca foi treinado nele, e é isso que a medição separa: o mecanismo
aceita a janela, o modelo não a aproveita.

| Contexto | E1 vanilla | E4 RoPE |
|---|---|---|
| 128 | 1,4248 | 1,3560 |
| 256 | 1,4226 | 1,3517 |
| 512 | não suportado | 1,3566 |
| 1024 | não suportado | 1,3721 |

As janelas têm o tamanho do contexto e não se sobrepõem, então cada linha
avalia 1.572.864 tokens e 7.870.583 bytes. É um pouco menos que os 1.575.936
tokens da avaliação padrão, porque as pontas que não fecham uma janela inteira
ficam de fora; por isso o BPB de 256 do RoPE aqui é 1,3517 e não 1,3522.


## Análise do roteamento

`python -m src.figuras_moe` lê `logs/e2_moe_h512_roteamento.json` e
`logs/e3_moe_h128_roteamento.json` e escreve três figuras em `figuras/`: a
fatia do tráfego top-1 por especialista e bloco, com escala divergente
centrada em 12,5%; a entropia normalizada por bloco; e a repartição dos dez
tokens mais frequentes no bloco 0. A tabela resumo sai em
`tabelas/roteamento.tex`.

Nenhuma das duas variantes colapsa. A fatia fica entre 0,090 e 0,159, contra
0,125 do valor justo, e a entropia entre 0,68 e 0,80. A especialização por
token é forte mesmo assim: no E2, 61% dos despachos de ` de` no bloco 0 vão
para o especialista 4, e 27% dos da vírgula vão para o especialista 1.

## Estrutura

```
src/          modelo, dados, treino, avaliação
app.py        interface local no Streamlit
configs/      um YAML por experimento
tests/        testes de shapes, máscara causal, parâmetros e retomada
logs/         CSV de cada treino, versionados
figuras/      figuras do MoE, geradas por src/figuras_moe.py
tabelas/      tabela LaTeX do roteamento, gerada pelo mesmo script
notebooks/    material do professor e o notebook de treino no Colab
docs/         enunciado, README do corpus e notas
```

## Ambiente

Verificado em 20/11/2026: Colab gratuito, Tesla T4 com 16 GB, Python 3.13.16,
PyTorch 2.14.1 com CUDA 13.0. A máquina local não tem GPU e serve para
pré-tokenização e testes de CPU.

O corpus não é versionado. Ele está no Google Drive do projeto e no link
compartilhado pelo professor, descrito em [docs/corpus-readme.md](docs/corpus-readme.md).

## Como reproduzir

Verificado localmente em 20/11/2026, em CPU, com o corpus e o tokenizador em
`WORK_DIR/corpus/`. O pré-processamento é feito uma vez e reutilizado; sem o
corpus, só o treino e a avaliação de uma partição falham, porque dependem dos
ids pré-tokenizados. A avaliação de um arquivo externo e a geração usam o
`tokenizer_16k/` do repositório quando o corpus não está na máquina.

```bash
# 1. Pré-tokenização e conferência contra o .parquet (uma vez, ~2 min)
python -m src.data --work-dir . --verificar-parquet

# 2. Testes
pytest

# 3. Fumaça de CPU, 30 passos, para checar o pipeline
python -m src.train --config configs/smoke_cpu.yaml

# 4. Benchmark de custo das otimizações (na GPU)
python -m src.benchmark --config configs/benchmark.yaml

# 5. Treino completo de um experimento
python -m src.run_session --config configs/e1_vanilla.yaml --max-hours 3

# 6. Avaliação de um checkpoint
python -m src.evaluate --checkpoint checkpoints/e1_vanilla_ultimo.pt \
    --saida logs/e1_avaliacao.json

# 6b. BPB de um arquivo de texto externo, no teste liberado depois do prazo.
# --formato auto detecta o formato: com marcador <|endoftext|> entre documentos
# usa a codificação do corpus, sem marcador lê corrido. Sem corpus na máquina,
# acrescente --tokenizer tokenizer_16k/tokenizer.json.
python -m src.evaluate --checkpoint checkpoints/e1_vanilla_ultimo.pt \
    --texto teste.txt --saida logs/e1_avaliacao_teste.json

# 7. Amostras de texto
python -m src.generate --checkpoint checkpoints/e1_vanilla_ultimo.pt \
    --temperature 0.8 --top-k 50 --top-p 0.95

# 8. Extrapolação de contexto; o vanilla só aceita até 256 e o erro é anotado
python -m src.extrapolacao --checkpoint checkpoints/e4_rope_ultimo.pt \
    --contextos 128 256 512 1024 --saida logs/e4_extrapolacao.json
```

O runner retoma do último checkpoint sozinho. Para recomeçar do zero, apague
`WORK_DIR/checkpoints/` ou passe `--sem-retomar`.

## Interface local

A interface mostra a geração e o BPB sem linha de comando. Ela chama as mesmas
funções da CLI, `gerar` e `bpb_de_ids`, e precisa apenas do repositório e dos
checkpoints: o tokenizador vem de `tokenizer_16k/` e o corpus não é necessário.

```powershell
pip install -r requirements.txt
python -m streamlit run app.py
```

O navegador abre em `http://localhost:8501`, numa tela de conversa: o texto
digitado no rodapé vira o começo de uma mensagem e a continuação do modelo
aparece como resposta. O botão "Settings", no topo, abre o painel com a pasta e
o arquivo de checkpoint, a temperatura, o top-k, o top-p, o número de tokens e a
semente; os valores ficam guardados enquanto a sessão durar. O botão "Measure
BPB" mede um texto colado e devolve o mesmo número do `evaluate.py`. A pasta dos
checkpoints já vem preenchida com a primeira existente entre `checkpoints/` e as
cópias do Drive em `Meu Drive/LLM_Final/checkpoints`.

O texto da interface é em inglês. O tema claro fica fixo em
`.streamlit/config.toml`: sem ele o Streamlit segue o modo escuro do navegador e
os botões e o campo de escrita ficam escuros com rótulo escuro. O arquivo
também esconde a barra do Streamlit, o botão de publicação e o indicador de
execução.

As cores seguem a página institucional da UFCG: azul `#2864AE`, amarelo
`#FABD10` e laranja `#EF5E25`. O site do Virtus não publica manual de marca, e a
paleta oficial da universidade não foi encontrada em documento público. Os
tokens ficam no início do CSS de `app.py`, num único bloco `:root`, para trocar
a paleta sem procurar cor no resto do arquivo.

## Checkpoints e hashes

E1 e E3 foram treinados em 20/11/2026 e o E2 e o E4 em 02/12/2026, na T4 do
Colab, porque os checkpoints originais das duas variantes se perderam; os
quatro usaram 837 passos e 27.426.816 tokens. O E5, também de 02/12/2026, usou
2511 passos e 82.280.448 tokens. O corpus tem partição de treino e de
validação, sem partição de teste; todo BPB reportado é de validação.

| Modelo | Arquivo | SHA-256 | Loss val | BPB validação |
|---|---|---|---|---|
| E1 | `e1_vanilla_ultimo.pt` | `b05d2d285e01c6bb88b5bf82170029a05fb78b7692823aac30b6468b77982449` | 4,9350 | 1,4231 |
| E2 | `e2_moe_h512_ultimo.pt` | `0015e4d503c7cc812ba819ee317e131d1548d6e440b2ffd04239011a030a9ac6` | 4,8820 | 1,4078 |
| E3 | `e3_moe_h128_ultimo.pt` | `a354e2a40ba3a3e0959205f4bb19541c4fa5ab3066e00229e772c6eecf6b2723` | 4,9173 | 1,4180 |
| E4 | `e4_rope_ultimo.pt` | `bc7c89824ffd65cdf14816f92e1579268abfe0d88cec508b23bf7cc79c73339c` | 4,6892 | 1,3522 |
| E5 | `e5_vanilla_3ep_ultimo.pt` | `8426d24f2a24951c8ac81255f83e72f5c84731552094fcda17f48e68dfd46a31` | 4,0831 | 1,1774 |

O retreino do E4 reproduziu a perda de 20/11 até a sexta casa decimal. O do E2
fechou 0,005 abaixo, diferença pequena mas acima do erro de medição do E4. A
causa provável está no roteamento: o top-2 decide por `argmax`, e uma diferença
numérica mínima entre sessões pode trocar o especialista escolhido no início do
treino e mudar a trajetória. O E4 não tem roteamento e não sofre disso.

O arquivo do E1 no Drive foi regravado em 26/11/2026 por uma sessão que retomou
o treino já terminado e salvou o estado outra vez, sem novo passo: o checkpoint
guarda o passo 837 e o `GradScaler` com `growth_tracker` 837 e escala 65536, sem
nenhum overflow nas 27,4M amostras. A regravação mudou 64 bytes e, com eles, o
hash. O hash da tabela é o do arquivo entregue; a perda de 4,9350 é a do CSV de
20/11, e a avaliação desse arquivo em 10/12/2026, em CPU, devolveu 4,9350 e BPB
1,4231 sobre os mesmos 1.575.936 tokens e 7.884.234 bytes.

## Documentos

- [PLANO.md](PLANO.md): desenho experimental, etapas e riscos.
- [TASKS.md](TASKS.md): 53 tarefas em ordem, com status.
- [docs/enunciado-classroom.md](docs/enunciado-classroom.md): texto da atividade no Classroom.
- [docs/enunciado-oficial.pdf](docs/enunciado-oficial.pdf): enunciado completo da atividade.
- [docs/corpus-readme.md](docs/corpus-readme.md): descrição do corpus e do tokenizador.
- [notebooks/atividade1_inicio_professor.ipynb](notebooks/atividade1_inicio_professor.ipynb): material de partida do professor.
