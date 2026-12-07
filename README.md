# Afinador digital — PDS 2026/2

Eric Naoki Sugauara Kamakawa (2669471) e Iago Leonardo Alves Martins Sitta (2669536)

O artigo está em `artigo/` (LaTeX para o Overleaf e o PDF compilado). As mudanças em relação à ficha de proposta
estão em [`MUDANCAS_DE_ESCOPO.md`](MUDANCAS_DE_ESCOPO.md).

## Instalação

```
pip install -r requirements.txt
```

## Modo em tempo real

```
python servidor.py
```

Abre `http://localhost:8765` no navegador. Clique em **Iniciar microfone** e permita o acesso.

| Opção | Padrão | Descrição |
|---|---|---|
| `--metodo` | `hibrido` | `hibrido`, `autocorrelacao` ou `fft` |
| `--N` | `2048` | tamanho do bloco a 8 kHz (256 ms) |
| `--K` | `5` | número de medidas na mediana |
| `--limiar` | `-50` | limiar de silêncio em dBFS |
| `--porta` | `8765` | porta HTTP/WebSocket |
| `--sem-filtro` | — | desliga o filtro IIR de rede (também dá para desligar na interface) |
| `--clareza` | `0.85` | clareza mínima para aceitar uma nota (0,6 gerava 2% de notas falsas no ruído real) |

A interface mostra o **espectro do bloco atual** (calculado no servidor) com os harmônicos da f0 marcados, o nível de cada
harmônico, o aviso de **fundamental fraca** (1º harmônico mais de 6 dB abaixo do maior) e o aviso de **possível erro de oitava**
(energia em ½ f0 acima de −24 dB).

O botão **Baixar registro (CSV)** salva todas as medidas da sessão (nota, f0, cents, clareza, RMS, tempo de processamento,
ida e volta e nível dos dois primeiros harmônicos). Para gerar os gráficos da sessão:

```
python analise_sessao.py                                  # usa o registro_afinador*.csv mais recente de Downloads
python analise_sessao.py caminho/registro_afinador.csv    # ou um CSV específico
```

Cada sessão vai para a sua própria pasta, `resultados/sessoes/sessao_AAAA-MM-DD_HH-MM-SS/`, com `registro.csv`
(cópia do CSV), `sessao.png` (f0 e desvio ao longo do tempo, latência medida e resumo de cada nota tocada), `toques.csv` e
`batidas.csv`/`batidas_resumo.csv` (por batida: tempo até a primeira nota e até a leitura estável, oitava no ataque, oscilação).

## Modo offline

```
python offline.py gravacoes/violao_E2_01.wav
```

Gera `_analise.csv` e `_analise.png` ao lado do arquivo. Outros formatos (mp3, m4a, mp4) precisam do ffmpeg instalado.

## Testes e validação

```
python avaliacao.py
python avaliacao.py --testes 1,2,7
```

Saídas em `resultados/tabelas` (CSV com `;` e vírgula decimal) e `resultados/figuras`.

| Teste | Conteúdo |
|---|---|
| 1 | tons sintéticos de 65 a 1047 Hz com desvios de ±50 cents |
| 2 | ruído branco com SNR de 30 a −10 dB |
| 3 | gravações reais da pasta `gravacoes` |
| 4 | harmônicos fortes, fundamental fraca/ausente e corda dedilhada |
| 5 | silêncio, ruído de ambiente e zumbido de 60 Hz |
| 6 | duas notas simultâneas |
| 7 | autocorrelação × FFT × híbrido para N e fs diferentes |
| 8 | latência do processamento, do WebSocket e até a leitura estável |
| 9 | repetibilidade (20 repetições) |

## Análises de PDS

```
python analise_pds.py
python analise_pds.py --analises 2,4
```

| Análise | Conteúdo | Figuras / tabelas |
|---|---|---|
| 1 | filtro de decimação FIR × IIR elíptico: magnitude, fase, atraso de grupo, resposta ao impulso, custo; aliasing sem filtro | `a1_filtro_decimacao.png`, `a1_aliasing.png`, `a1_*.csv` |
| 2 | filtro IIR de rede (passa-altas 40 Hz + notch 60/120/180 Hz): plano z, H(z) por seção, resposta em frequência, constantes de tempo, impacto nas notas | `a2_filtro_rede_iir.png`, `a2_*.csv` |
| 3 | janelas (retangular, Hann, Hamming, Blackman) e zero-padding: DTFT, vazamento e erro da FFT | `a3_janelas.png`, `a3_erro_janela_zp.png`, `a3_*.csv` |
| 4 | modelo teórico do erro da autocorrelação × erro medido no teste 1 | `a4_modelo_erro_autocorrelacao.png`, `a4_modelo_erro.csv` |

A análise 4 usa a tabela bruta do teste 1, então rode `avaliacao.py` antes.

## Gravações reais

```
python analise_gravacoes.py
python analise_gravacoes.py --clareza 0.6 --sem-filtro
```

Lê `gravacoes/violao_NOTA_BB.wav` (BB = bateria), separa as batidas e compara o afinador com duas referências:
a FFT de 1 s a 48 kHz (janela de Hann, zero-padding 8× e interpolação parabólica) e, quando existir,
a frequência lida no app do celular (`gravacoes/referencia.csv`, colunas `arquivo;hz_app`).
A parte estável de cada batida vai de 0,8 a 2,0 s após o ataque.

| Bateria | Conteúdo |
|---|---|
| 01 | violão afinado (afinador do Google) |
| 02 | violão desafinado por acaso (primeira rodada) |
| 03 | desafinado de propósito (±20 cents, Hz anotado no app) |
| 04 | Lá a ~−60 cents (passa de meio semitom) |

| Figura / tabela | Conteúdo |
|---|---|
| `g1_medido_vs_referencia.png`, `g0_batidas.csv`, `g0_resumo_gravacoes.csv` | desvio medido × FFT de 1 s × app, por batida |
| `g2_harmonicos.png`, `g2_*.csv` | espectro do E2 (fundamental 17 dB abaixo do 2º harmônico no ataque), peso e desvio dos harmônicos |
| `g3_acerto_ataque.png`, `g3_acerto_ataque.csv` | acerto de nota em função do tempo após o ataque |
| `g4_ruido_quarto.png`, `g4_ruido_quarto.csv` | ruído real do quarto: nível × limiar e clareza × notas falsas |
| `g5_repetibilidade.png`, `g5_repetibilidade.csv` | desvio-padrão entre as 5 batidas |
| `g6_meio_semitom.png` | corda a −60 cents exibida como a nota vizinha |
| `g7_decaimento.png`, `g7_decaimento.csv`, `g3_tipos_de_erro.csv` | a nota começa mais aguda e baixa enquanto o som decai; tipos de erro por corda |

## Resumo final

```
python resumo_final.py
```

Rode depois de `avaliacao.py`, `analise_gravacoes.py` e, se houver, `analise_sessao.py` (usa a sessão mais recente).

| Figura / tabela | Conteúdo |
|---|---|
| `metas_x_resultados.png`, `metas_x_resultados.csv` | cada meta da ficha com o resultado medido e a situação (atendida, parcial, não atendida) |
| `latencia.png` | orçamento de latência (bloco, janela, rede, processamento) e medidas reais |
| `duas_notas.png` | o que cada método mostra com duas notas simultâneas (teste 6) |

Nome das gravações do teste 3: `fonte_NOTA_numero.wav`, por exemplo `violao_E2_01.wav`, `voz_A3_02.m4a`, `flauta_C5_01.wav`.

## Arquivos

| Arquivo | Função |
|---|---|
| `pds.py` | cadeia de PDS: DC, reamostragem, filtro IIR de rede, RMS, autocorrelação normalizada, FFT, híbrido, nota e cents |
| `servidor.py` | servidor HTTP + WebSocket (só biblioteca padrão + numpy) |
| `web/index.html` | interface: captura com Web Audio API, medidor e histórico |
| `offline.py` | análise de arquivos de áudio |
| `sinais.py` | geração de sinais de teste |
| `avaliacao.py` | bateria de testes |
| `analise_pds.py` | análises dos filtros, janelas e modelo de erro |
| `analise_gravacoes.py` | análise das gravações reais do violão |
| `analise_sessao.py` | gráficos de uma sessão ao vivo a partir do CSV da interface |
| `analise_hipotese.py` | teste da hipótese da seção V-E: por que o afinador difere da FFT de 1 s (ponderação dos harmônicos, ablação, estabilidade da fundamental) |
| `resumo_final.py` | metas da ficha × resultados, latência e duas notas |
| `cliente_teste.py` | cliente WebSocket usado no teste de latência |
| `MUDANCAS_DE_ESCOPO.md` | o que mudou em relação à proposta e por quê |
| `artigo/` | artigo (LaTeX/Overleaf) e PDF |

## Publicar no GitHub

Crie um repositório vazio no GitHub (sem README) e, dentro desta pasta:

```
git init
git add .
git commit -m "Afinador digital: código, gravações, resultados e artigo"
git branch -M main
git remote add origin https://github.com/USUARIO/NOME-DO-REPOSITORIO.git
git push -u origin main
```

O `.gitignore` já deixa de fora `__pycache__`, as saídas de `offline.py` e os arquivos auxiliares do LaTeX. As gravações (cerca de 31 MB) cabem no limite do GitHub. Depois, troque `[link do repositório]` (em vermelho, na seção III do artigo) pelo endereço do repositório.
