# Resumo das mudanças — revisão de 30/11/2026

Este arquivo resume tudo o que foi alterado no código, nos resultados e no `Paper.tex`
nesta revisão, e por quê. Para reproduzir os resultados, veja o `README.md`.

---

## 1. Problemas encontrados na versão anterior

| # | Problema | Consequência |
|---|----------|--------------|
| 1 | FNN treinada com lr = 1e-5, paciência = 5, dropout 0,2–0,5 e BatchNorm | A FNN praticamente não saía da inicialização: no DGP linear o MSE mediano era 0,70, contra uma variância de *y* de no máximo ~0,16. O Spearman dos métodos post-hoc ficava em torno de 0, e a "vantagem" da Neural IOM era um artefato. |
| 2 | `best_model_state = model.state_dict()` guarda referências, não uma cópia | O early stopping nunca restaurava o melhor modelo, só a última época. |
| 3 | Seleção de arquitetura (NAS) pelo MSE de **teste** | Vazamento de informação; o paper dizia "validação". |
| 4 | Trials com p = 1 | O cosseno de dois escalares positivos é sempre 1, o que inflava todos os métodos (~22% dos trials). |
| 5 | Métrica "Top-K rank" com k = p | Idêntica ao Spearman (explicava as células iguais nas tabelas); com p = 1 retornava 0 em vez de NaN. |
| 6 | "Verdade" definida de forma diferente em cada DGP | Nos dinâmicos era β²·Var(x); no Cobb-Douglas, uma participação em ln y, e não α. |
| 7 | DGPs dinâmicos com `StandardScaler` | Cerca de metade das entradas negativas virava ln(1e-6) = −13,8 dentro da Neural IOM. |
| 8 | Dropout entre camadas Cobb-Douglas | Uma unidade zerada entrava na camada seguinte como ln(1e-6). |
| 9 | Solow: variável `rnna` (estoque de capital agregado) nos scripts 1 e 3; a tabela do modelo aumentado comparava com os coeficientes **publicados** por MRW (1992) rotulados como "OLS" | O OLS local era (0,43; −0,08; 2,81), não (0,69; −1,73; 0,66). O paper também dizia que a estimação era in-sample, mas os scripts 2_x faziam split. |
| 10 | `Paper.tex` usava `threeparttable` sem carregar o pacote | Não compilava. |
| 11 | Caminhos absolutos fixos no código, 12 scripts quase idênticos, `__pycache__` versionado, README de outro projeto | Reprodutibilidade ruim. |

---

## 2. Mudanças no código

### Núcleo (`src/functions/`)
- **`training.py` (novo):** loop de treino compartilhado. Guarda o melhor estado com `copy.deepcopy`, restaura ao final, aceita mini-batch opcional e usa early stopping pela validação.
- **`neural_network_function.py`:** usa o loop novo. A padronização de X e y passa a ser feita **dentro** do modelo (camada `Affine` com buffers fixos), de modo que a rede recebe e devolve valores nas unidades originais e as elasticidades/atribuições continuam válidas. A interface de `train_model` foi mantida.
- **`log_cobb_douglas_act_function.py`:** forward vetorizado (`log_x @ alphasᵀ + b`). Na versão sem restrição, a inicialização é `(1 + 0,1·N(0,1)) / input_dim`, perto de uma média geométrica com retornos constantes; a antiga U(0; 0,1) fazia o produto das matrizes encolher com a profundidade.
- **`log_cobb_doulgas_neural_network_function.py`:** usa o loop novo. As entradas são divididas pelo máximo do treino dentro do modelo; isso as leva para (0, 1], como supõe o Teorema 2, e não altera as elasticidades (o bias absorve a escala). Inclui `LogSpaceMSELoss`. O docstring desaconselha dropout/BatchNorm.
- **`data_generator.py` (reescrito):**
  - `elasticity_at_means` define uma "verdade" única para todos os DGPs: a elasticidade da média condicional no ponto médio (= β_j x̄_j / x̄'β no linear; = α_j no Cobb-Douglas; 0 nos distratores).
  - As features dinâmicas são AR/ARMA padronizadas e deslocadas para média 3 (positivas).
  - No DGP linear/fatores, os distratores vêm do **mesmo** processo (no de fatores, ficam correlacionados com as variáveis relevantes).
  - Usa `np.random.Generator` para que cada trial seja reprodutível.
- **`feature_impact.py`:** novas funções `neural_iom_elasticities` (produto A⁽ᴸ⁾···A⁽¹⁾), `fnn_elasticity_at_point` e `fnn_average_elasticity` (autograd), `cosine`, `spearman` (NaN quando degenerado), `pairwise_rank_agreement` (ignora pares empatados na verdade) e `elasticity_mae`. As funções antigas foram mantidas.

### Simulação (`src/data_simulation/`)
- **`run_simulation.py` (novo, substitui `experiment_{1..12}_gpu.py`):**
  - um único script parametrizado; um seed por trial; grava uma linha por trial e retoma de onde parou;
  - NAS pela validação, com 5 candidatos por modelo; p ≥ 2;
  - divisão cronológica nos DGPs dinâmicos;
  - novos comparadores: OLS em logs, OLS em níveis, elasticidade da FNN nas médias;
  - a Neural IOM não tem dropout e não tem restrição de retornos constantes (que coincidiria com a verdade em vários DGPs e a favoreceria);
  - Adam com lr = 1e-3, batch completo, até 2.000 épocas, paciência de 50;
  - FNN com dropout {0; 0,1; 0,2} e sem BatchNorm.
- **`summarize.py` (novo):** médias com IC de 95%, diferenças pareadas (Neural IOM − comparador, com IC e teste de Wilcoxon) e tabelas LaTeX. Com `--inject`, as tabelas são inseridas no `Paper.tex` entre marcadores.

### Solow (`src/empirical_application/Solow/`)
- **`solow.py` (novo, substitui `empirical_application_{1,2,2_1,2_2,2_3,3}.py`):**
  - **Dados:** `csh_i` (taxa de investimento) em vez de `rnna`; g + δ = 0,05 nas duas especificações; uma linha por país.
  - **Benchmark:** OLS sobre os **mesmos dados**. MRW aparece apenas como contexto.
  - **Partições:** 20 partições aleatórias 70/15/15, com médias e IC.
  - **Neural IOM:** recebe as variáveis em níveis, com loss em ln y (mesma classe do OLS log-log). Usa lr = 2e-2: com 5e-3, o early stopping numa validação de ~23 países parava antes de convergir.
  - **FNN:** é comparada pela elasticidade média (autograd, com sinal); os métodos post-hoc, que não têm sinal, são comparados com |β_OLS|.
  - **Saídas:** OLS na amostra completa com erros-padrão HC1, e figura de estática comparativa com OLS, Neural IOM e FNN.
- **`solow_converged.py` (novo):** treina a Neural IOM até convergir (sem early stopping) nas mesmas partições, para separar a classe de funções (igual à do OLS log-log) do encolhimento causado pelo early stopping.
- **`make_tables.py` (novo):** gera as tabelas da Seção 5 (incluindo a linha "trained to convergence") e as injeta no `Paper.tex`.

### Testes, ambiente e organização
- **`tests/test_core.py` (novo, 10 testes, todos passam em ~10 s):**
  - a verdade do Cobb-Douglas é igual a α;
  - Propriedade 1: o produto das matrizes é igual à elasticidade por autograd, com e sem softmax (e preserva retornos constantes);
  - o early stopping restaura de fato o melhor estado;
  - a FNN atinge o nível do ruído;
  - a Neural IOM recupera α e é invariante à escala das entradas;
  - métricas.
- **Ambiente `rl`:** instalados `captum==0.9.0`, `shap==0.54.1` e `pytest==9.2.0`. Exportados `environment.yml` e `requirements.txt`. Observação: o `torch` dessa máquina está em `~/.local`, fora do env; por isso foi listado explicitamente no `environment.yml`.
- **Organização:**
  - scripts antigos, resultados antigos e a pasta `test/` foram movidos para `deprecated/`;
  - `.gitignore` criado; `__pycache__` removido do git;
  - `README.md` reescrito; READMEs obsoletos arquivados ou removidos.
  - Os scripts de Balassa-Samuelson (fora do paper) não foram alterados.

---

## 3. Execução e testes

- `pytest`: 10/10 testes passando.
- **Simulação:** foi interrompida por decisão do autor. Ficaram **326 trials** (19 a 36 por experimento) em `results/simulation/experiment_*/trials.csv`. O texto do paper diz isso explicitamente. Para completar: `python -m src.data_simulation.run_simulation --experiment all --trials 100 --workers 4 --n-candidates 5 --patience 50` (retoma de onde parou); ~1,5 min por trial e por núcleo, ~0,4–0,9 GB de RAM por worker. A primeira tentativa com 12 workers, mais o Solow e o VSCode, estourou a memória (15 GB) e o kernel matou o VSCode.
- **Solow:** rodou completo (20 partições por especificação, mais a versão treinada até convergir). Resultados em `results/solow/<spec>/` e figuras em `Figures/`. Uma primeira execução com lr = 5e-3 na Neural IOM foi descartada: com esse lr, o early stopping parava muito antes da convergência.
- **Paper:** o corpo compila sem erros e sem referências indefinidas (47 páginas) com um preâmbulo substituto (`article`), já que a classe `sn-jnl` não está instalada aqui.

---

## 4. Principais resultados novos (e o que mudou nas conclusões)

**Simulação**
- Com a FNN bem treinada, os métodos post-hoc recuperam direção e ranking das elasticidades tão bem quanto (ou melhor que) a Neural IOM. **A afirmação anterior de superioridade da Neural IOM não se sustenta**: as diferenças significativas favorecem a Neural IOM quase só no DGP Cobb-Douglas, onde ela está corretamente especificada.
- Em **magnitude** (MAE das elasticidades), a Neural IOM é exata no Cobb-Douglas, melhor que o OLS em logs em todos os outros DGPs (porque é ajustada em níveis) e comparável à elasticidade da FNN nas médias: melhor em 3 experimentos, empate em 5, pior em 4.
- Em previsão, ela é pior que a FNN sempre que o DGP não é log-linear (classe restrita).

**Solow** (20 partições por especificação)
- **Textbook (157 países):** OLS na amostra completa: 0,96 (EP 0,13) para I/Y e −0,79 (EP 0,62) para n + g + δ, R² = 0,28. A Neural IOM escolhida pela validação acerta os sinais em 100% das partições, mas coincide com o OLS em só 6/20 (média 0,86 e −1,61; cosseno 0,88).
- **Aumentado (129 países):** o OLS dá coeficiente **positivo** (1,26, EP 0,55) para ln(n + g + δ), contrário à teoria; hc = 3,27. A Neural IOM coincide com o OLS em 4/20 partições, com sinais iguais em 65%.
- **Treinada até convergir** (`solow_converged.py`), a Neural IOM reproduz o OLS nas 40 partições (diferença máxima de 0,001). Os desvios vêm do early stopping numa validação de ~20 países, que funciona como encolhimento implícito.
- **FNN:** ajuste melhor (R² 0,53 e 0,75). A elasticidade média tem os mesmos sinais do OLS em 100% e 90% das partições; SHAP e GradientSHAP reproduzem a importância relativa (cosseno 0,95–0,97 com |β|); IG, DL, FA e NT ficam menos próximos (0,48–0,76).

---

## 5. Mudanças no `Paper.tex`

- Removida a lista de TODOs do cabeçalho (todos resolvidos) e adicionado `\usepackage{threeparttable}`.
- **Resumo, introdução (contribuições e roteiro), discussão, limitações e conclusão** reescritos de acordo com os novos resultados. Saíram as afirmações de superioridade e entraram a não identificação dos caminhos internos e o fato de a vantagem estar nas magnitudes, não na direção.
- **Seção 4 (metodologia):** DGPs como implementados, verdade única (elasticidade nas médias), novos comparadores, NAS pela validação, sem dropout na Neural IOM, padronização embutida, p ≥ 2, métricas revistas (sai o Top-K rank, entram a concordância de pares e o MAE das elasticidades) e diferenças pareadas; configuração computacional real.
- **Seção 4 (resultados):** texto novo, conferido contra os números.
- **Seção 5:** dados (`csh_i`, g + δ = 0,05, número de países), protocolo (split 70/15/15 × 20 partições, OLS local como benchmark, MRW só como contexto), resultados e estática comparativa refeitos; figuras novas em `Figures/comparative_statics_{textbook,augmented}.png`.
- **Apêndice:** tabelas antigas substituídas por tabelas geradas automaticamente (cosseno, Spearman, concordância de pares, MAE das elasticidades, diferenças pareadas e erros de previsão, para os DGPs estáticos e dinâmicos; e duas tabelas do Solow).
- **Compilação:** a classe `sn-jnl` e vários pacotes (`floatrow`, `threeparttable`, `esdiff`…) não estão instalados nesta máquina. O corpo foi validado com um preâmbulo substituto (classe `article`); a compilação final com `sn-jnl` + `sample.bib` precisa ser feita no Overleaf ou numa máquina com TeX Live completo. `sample.bib` e as figuras antigas não estão no repositório.

---

## 6. Pendências e recomendações

1. Completar a simulação (≥ 100 trials por experimento) antes de submeter.
2. Na Seção 5, decidir se a Neural IOM deve ser apresentada com early stopping (protocolo atual) ou treinada até convergir (que reproduz o OLS). O texto atual apresenta as duas.
3. Resolver o problema de identificação dos caminhos internos (fixar a topologia, por exemplo com uma matriz insumo-produto real) ou retirar a decomposição por caminhos das contribuições.
4. Para que o paper traga algo novo: sair da classe log-linear (nós CES ou somas de Cobb-Douglas, com elasticidade local exata E(x) = S⁽ᴸ⁾A⁽ᴸ⁾···S⁽¹⁾A⁽¹⁾ e restrições teóricas impostas por construção) e testar contra FNN + autograd e OLS translog em amostras pequenas.
5. Verificar a literatura sobre redes com restrições de forma / "economics-informed" antes de reposicionar.
6. Conferir no Overleaf a compilação com `sn-jnl` e o `.bib`.

---

# Revisão 2 — 30/11/2026 (paper só com Cobb-Douglas, três mensagens)

## Decisões
- O nó CES (alternativa B) fica para outro paper. Este paper fica só com Cobb-Douglas.
- Os 12 DGPs antigos (lineares, fatores, ARMA, AR) foram trocados por 5 DGPs organizados como uma
  escada de especificação. Resultados antigos em `results/simulation_v2_326trials_12dgps/`.

## Código
- `data_generator.py`: `lognormal_features` e `multiplicative_cd` (Cobb-Douglas/translog com erro
  multiplicativo homo ou heterocedástico, entradas correlacionadas e irrelevantes).
- `run_simulation.py`: 5 experimentos (CD homocedástico, CD heterocedástico, CD correlacionado
  + 3 irrelevantes, translog, aditivo com interação + 2 irrelevantes; no Exp. 5, `x1·x2` deixou de ser
  entrada porque era colinear com `ln x1 + ln x2`); novos benchmarks: **PPML** e **IG com sinal e
  escala**; post-hoc reduzido a SHAP e IG; 3 candidatas de arquitetura por modelo; 50 trials.
- Novo `bootstrap_coverage.py`: cobertura dos ICs de 95% (bootstrap percentil e por erro-padrão)
  da Neural IOM, contra PPML-HC1 e OLS-HC1 (Exp. 1–2, n = 1.000, 30 trials, B = 100).
- Novo `loss_equivalence.py`: IOM até convergir com MSE ≡ NLS e com Poisson ≡ PPML.
- Novo `inference_tables.py`: tabelas de cobertura, equivalência e PWT, com `--inject`.
- Novo `src/empirical_application/PWT/labour_share.py`: e_H com EF de país e ano (OLS, PPML, Neural IOM
  com EF multiplicativos), comparado com o `labsh`.
- `summarize.py`: tabelas para os 5 experimentos; tabelas do corpo (`simulation-main`) e do apêndice.
- `Solow/make_tables.py`: removidas as linhas do CES.

## Resultados principais
| | Exp.1 | Exp.2 | Exp.3 | Exp.4 | Exp.5 |
|---|---|---|---|---|---|
| MAE elasticidades, Neural IOM | 0,016 | 0,042 | 0,034 | 0,022 | 0,090 |
| PPML | 0,011 | 0,018 | 0,019 | 0,014 | 0,034 |
| OLS log-log | 0,010 | 0,057 | 0,015 | 0,025 | 0,013 |
| FNN autograd | 0,068 | 0,069 | 0,056 | 0,060 | 0,057 |
| IG com sinal e escala | 0,104 | 0,112 | 0,073 | 0,117 | 0,166 |
| Spearman SHAP (média de \|·\|) | 0,92 | 0,94 | 0,95 | 0,94 | 0,93 |
| Spearman Neural IOM | 0,93 | 0,89 | 0,95 | 0,94 | 0,92 |

- Neural IOM convergida (1 camada, sem early stopping): MAE 0,014 / 0,025 / 0,031 / 0,021 (= NLS).
- Cobertura do bootstrap da IOM: 0,93–0,94 (Exp. 1) e 0,90–0,92 (Exp. 2); OLS log-log no Exp. 2: 0,71.
- PWT: e_H = 0,451 (IOM), 0,459 (OLS), 0,464 (PPML); `labsh` 0,518 (0,554 ponderado).

## Paper
- Resumo, introdução, contribuições, problema de pesquisa, nova Remark `rem:loss`, Seção 4,
  Seção 5 (ajustes), nova Seção 6 (PWT), discussão, limitações e conclusão reescritos.
- A afirmação "melhor que OLS em logs em todos os DGPs" foi retirada: ela vinha de DGPs sem ruído
  ou lineares. A versão atual diz que o resultado depende da perda e do tipo de erro.
- Novas referências em `references_new.bib`.


# Revisão 3 (2026-11-30, noite)

## O que mudou
- **Exp. 5 trocado**: o aditivo com interação saiu; entrou CES com complementaridade forte
  (σ ~ U(0,2; 0,4), retornos constantes, ruído multiplicativo com desvio 0,1, + 2 irrelevantes).
  O motivo: na média das variáveis, qualquer DGP suave é bem aproximado por um ajuste log-linear
  (no aditivo, o OLS em logs foi o melhor), então a elasticidade na média não mede o custo da má especificação.
- **Nova métrica: elasticidade local** (erro em cada uma de 1.000 observações de teste), nos Exps. 4 e 5.
  Nova tabela `tab:local_mae` no corpo do paper.
- **IOM convergida na tabela principal**: linha "Neural IOM, trained to convergence" (vem do
  `loss_equivalence.py`, mesmas amostras), também nas diferenças pareadas contra a FNN.
- **PWT**: nova linha com a FNN (autograd, média amostral) e os mesmos EF, perda e bootstrap
  (`labour_share_fnn.py`). Corrigido o texto "mais peso às grandes economias".
- Retiradas do paper as frases sobre "versão anterior" do estudo.
- Resultados antigos dos Exps. 4 e 5 em `results/simulation_v3_before_ces/`.

## Resultados novos
| MAE na média | Exp.1 | Exp.2 | Exp.3 | Exp.4 | Exp.5 (CES) |
|---|---|---|---|---|---|
| IOM (early stopping) | 0,016 | 0,042 | 0,034 | 0,022 | 0,023 |
| IOM convergida | 0,014 | 0,025 | 0,031 | 0,021 | 0,023 |
| PPML | 0,011 | 0,018 | 0,019 | 0,014 | 0,019 |
| OLS log-log | 0,010 | 0,057 | 0,015 | 0,025 | 0,016 |
| FNN autograd | 0,068 | 0,069 | 0,056 | 0,060 | 0,035 |

- IOM convergida melhor que a FNN na média nos 5 experimentos (todos significativos).
- Elasticidade local: Exp. 4 empate (IOM 0,094; FNN 0,098); Exp. 5 a FNN tem metade do erro
  (0,057 contra 0,115); OLS e PPML têm o mesmo erro da IOM (custo da classe de funções).
- SHAP × IOM no ranking: sem diferença em 4 de 5; no Exp. 5 a IOM ordena um pouco melhor.
- PWT: FNN e_H = 0,469 (s.e. 0,126; inicializações entre 0,388 e 0,472) contra IOM 0,451 (0,094; 0,451–0,455).
