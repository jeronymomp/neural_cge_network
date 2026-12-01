# NOTAS — artigo Neural IOM (ler isto primeiro)

Atualizado: 2026-11-30 (terceira revisão do dia). Histórico em `MUDANCAS.md` (seções "Revisão 2" e "Revisão 3").
Objetivo: permitir continuar o trabalho numa conversa nova, sem depender do histórico.

---

## 1. Situação em uma frase

O paper ficou **só com Cobb-Douglas** (a alternativa B, com nó CES, será **outro paper**). Ele foi
reescrito em torno de três mensagens, agora com os números da nova simulação (5 DGPs × 50 trials),
do estudo de cobertura do bootstrap, da verificação "perda → estimador" e de uma nova aplicação com a
participação do trabalho na PWT.

## 2. As três mensagens do paper (como ficaram após os testes)

1. **Sinal e escala, não ranking.** O SHAP padrão (média de |·|) ordena as variáveis tão bem quanto a
   Neural IOM (Spearman sem diferença significativa em nenhum DGP), mas não tem sinal nem escala de
   elasticidade. O IG "com sinal e escala" (baseline zero, sem abs, ÷ previsão média) erra 1,8–6,5×
   mais que a Neural IOM (significativo nos 5 DGPs).
2. **Magnitude.** Na média das variáveis, a IOM convergida é mais precisa que a elasticidade da FNN
   por autograd nos 5 experimentos (significativo), inclusive no translog e no CES (Exp. 5, novo).
   **Elasticidade local** (Exps. 4 e 5, tabela `tab:local_mae`): empate no translog; no CES a FNN
   tem metade do erro (0,057 contra 0,115), e OLS/PPML erram como a IOM (custo da classe log-linear). **Contra os estimadores
   econométricos, quem decide é a perda (Remark `rem:loss`):** IOM com MSE em níveis = NLS; com
   deviance de Poisson = PPML (diferença máx. ~2e-2, média ~1e-3). Logo:
   - o OLS em logs é melhor sob erro homocedástico (Exp. 1, 3, 5);
   - no Exp. 2 (heterocedástico), o OLS em logs é viesado (MAE 0,057) e a IOM convergida não (0,025);
   - o PPML é o melhor nos Exp. 2 e 4.
   **A frase original "IOM melhor que OLS em logs em todos os DGPs" NÃO se sustenta e foi retirada.**
3. **Solow:** treinada até convergir (perda em ln(Y/L)), a IOM = OLS em 40/40 partições.
   **PWT (seção nova):** e_H da IOM com EF de país e ano, CRS = 0,451 (s.e. 0,094, bootstrap por
   país; 10 inicializações entre 0,451 e 0,455), contra `labsh` médio de 0,518 (0,554 ponderado);
   OLS-FE 0,459, PPML-FE 0,464, FNN-FE (autograd) 0,469 (s.e. 0,126; instável entre inicializações,
   0,39–0,47). 118 países, 3.540 obs., 1990–2019.
   (O piloto antigo "0,509 = 0,509" usava outra amostra; não usar.)

Também: o bootstrap da IOM tem cobertura de 0,93–0,94 (Exp. 1) e 0,90–0,92 (Exp. 2); o PPML-HC1 tem
0,93/0,89; o OLS em logs tem 0,94/**0,71**.

## 3. Estado do `Paper.tex`

- Reescritos: resumo, introdução (pergunta + 3 respostas + contribuições), parágrafo do problema
  de pesquisa (resumos post-hoc sem sinal), nova **Remark `rem:loss`**, Seção 4 inteira (desenho e
  resultados), ajustes na Seção 5 (Solow), **nova Seção 6 `sec:pwt`**, discussão, limitações, conclusão.
- O **nó** CES aparece só como trabalho futuro genérico ("enlarging the function class"). O CES entra no paper
  apenas como **DGP** de comparação (Exp. 5), com autorização do autor (30/11).
- Tabelas geradas por script entre marcadores `% BEGIN AUTO ...`:
  - `simulation-main` (corpo: MAE das elasticidades, MAE local nos Exps. 4–5 e Spearman) e `simulation-tables` (apêndice: diferenças
    pareadas, cosseno, concordância de pares, MSE) → `python -m src.data_simulation.summarize --inject`;
  - `inference-tables` (cobertura + equivalência de perda) e `pwt-table` → `python -m src.data_simulation.inference_tables --inject`;
  - `solow-tables` (já **sem** as linhas do CES) → `python -m src.empirical_application.Solow.make_tables --inject`.
- **Referências novas** em `references_new.bib` (copiar para o `sample.bib` do Overleaf): `silva2006log`,
  `efron1994introduction`, `wei2026shape` (**completar os prenomes dos autores**), `gollin2002getting`.
- Compila com preâmbulo `article` substituto (49 páginas); falta compilar com `sn-jnl` + `sample.bib`.

## 4. Pendências / riscos para a submissão (IAAE / RES)

- Título trocado (30/11) para "Reading Elasticities from the Weights: A Cobb–Douglas Input–Output Neural Network";
  a pergunta de pesquisa não promete mais "decompor em canais". O Teorema 1 (tipo Hornik) e o Corolário
  foram para o apêndice (A.1), citados na Seção 3.3; a Seção 2 explica por que a simulação usa só SHAP e IG.
- A IOM selecionada por early stopping é pior que a convergida (Exp. 2: 0,042 vs 0,025). As duas
  aparecem na Tabela 1 (a convergida vem de `loss_equivalence.py`, mesmas amostras).

- O Solow ainda reporta os 6 métodos post-hoc antigos (SHAP, IG, DL, GS, FA, NT); na simulação, só SHAP e IG.
- A tabela do Solow vem de `results/solow/<spec>/runs.csv`, que também tem colunas do CES (ignoradas).

## 5. Paper futuro (CES) — material guardado

- Código: `src/functions/cd_mixture.py`, `src/option_b/` (viabilidade, análise, piloto PWT);
  resultados em `results/option_b/`. O Solow com nó CES está nas colunas `cdmix_ces` de `results/solow/*/runs.csv`.
- Teoria verificada: `E(x)=S⁽ᴸ⁾A⁽ᴸ⁾···S⁽¹⁾A⁽¹⁾`; com CRS, a rede é crescente, côncava e HD1 por construção;
  `∂E_j/∂ln x_j = ρ·Var_s(α)`. Pendências: ρ tem duas bacias (iniciar pelos dois sinais e também por ρ≈1);
  ν (grau de homogeneidade) aprendido; DGPs fora da classe; p = 10.
- Literatura próxima: Wei, Sang, Prokhorov & Ma (2026, JPA 65:13); código em
  https://github.com/ZWeiSTAT/shape-constrained_neural_networks

## 6. Ambiente e cuidados

- Python: `/home/jeronymo/miniconda3/envs/rl/bin/python` (env `rl`; o torch está em `~/.local`). Rodar da raiz com `python -m ...`.
- Testes: `python -m pytest -q tests` (10, todos passando).
- Memória: 15 GB; ≤ 4–6 processos leves. Não usar `pkill -f` com padrões que casem com o próprio shell.
- Resultados antigos (12 DGPs, 326 trials) arquivados em `results/simulation_v2_326trials_12dgps/`;
  Exps. 4 e 5 anteriores ao CES em `results/simulation_v3_before_ces/`.
- Nada foi commitado.
