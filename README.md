# Afinador digital web — PDS 2026/2

Afinador em tempo real: o navegador capta o microfone e envia o áudio por WebSocket para um servidor em Python,
que estima a frequência fundamental, identifica a nota mais próxima e devolve o desvio em cents.
O foco do projeto é a **análise**: erro de estimação, desempenho, latência e limitações, medidos com sinais sintéticos,
gravações reais de violão e uma sessão ao vivo.

**Autores:** Eric Naoki Sugauara Kamakawa (RA 2669471) e Iago Leonardo Alves Martins Sitta (RA 2669536)

- Artigo: [`artigo/Artigo_Afinador_Digital.pdf`](artigo/Artigo_Afinador_Digital.pdf) (fonte LaTeX para o Overleaf na mesma pasta)
- Mudanças em relação à ficha de proposta: [`MUDANCAS_DE_ESCOPO.md`](MUDANCAS_DE_ESCOPO.md)
- Repositório: <https://github.com/Iago2047/afinador-digital-pds>

## Principais resultados

| Medida | Resultado |
|---|---|
| Erro em tons sintéticos (65 a 1047 Hz, 343 casos) | máximo de 0,97 cent (método híbrido) |
| Gravações reais de violão (95 batidas, 4 baterias) | diferença mediana de 1,9 cent em relação à FFT de 1 s; 96% das batidas dentro de ±5 cents |
| Acerto de nota | 95,1% dos blocos; erro de oitava de 4,6% no total e 19,8% no Mi grave (E2), concentrado no ataque |
| Notas falsas no ruído real do quarto | 0% com clareza mínima de 0,85 (2,0% com 0,6) |
| Repetibilidade entre batidas | desvio-padrão máximo de 1,2 cent |
| Latência (sessão ao vivo no navegador) | ida e volta de 3,1 ms, incluindo 1,9 ms de processamento; estimada em cerca de 195 ms com bloco e janela; leitura estável em 120 a 260 ms no D3, B3 e E4 |
| Diferença entre o afinador e a FFT de 1 s | vem da ponderação dos harmônicos; usando só a fundamental, a diferença mediana cai para 0,36 cent |
| Testes complementares (violão) | batidas fortes começam até 29 cents acima; a fundamental fraca no ataque aparece também no celular (vem do violão); o corpo ressoa em 109–126 e 170 Hz; com duas cordas juntas, o afinador exibe "Sem nota definida" em 84–100% dos blocos (4ª e 3ª maior) |

A principal limitação é o erro de oitava no ataque do Mi grave: no ataque, a fundamental de 82 Hz chega cerca de 17 dB
abaixo do 2º harmônico (3 dB na parte estável).

## Como funciona

```
navegador (Web Audio API, blocos de 64 ms)
   └─ WebSocket ─> servidor Python
                     remove DC -> FIR anti-aliasing + decimação 48 kHz -> 8 kHz -> filtro IIR de rede (40 Hz + notches 60/120/180 Hz)
                     -> janela de 2048 amostras (256 ms) -> limiar de energia (-50 dBFS)
                     -> autocorrelação normalizada (escolhe a fundamental) + FFT com Hann e zero-padding (refina pelos harmônicos)
                     -> clareza mínima -> mediana das últimas 5 medidas -> nota MIDI e cents
   <─ WebSocket ─ nota, Hz, cents, clareza, espectro
```

## Instalação

Python 3.10 ou mais recente.

```
git clone https://github.com/Iago2047/afinador-digital-pds.git
cd afinador-digital-pds
pip install -r requirements.txt
```

Dependências: NumPy, SciPy, pandas e Matplotlib. O servidor usa só a biblioteca padrão e NumPy/SciPy.

## Modo em tempo real

```
python servidor.py
```

Abre `http://localhost:8765` no navegador (use `--sem-navegador` para não abrir automaticamente).
Clique em **Iniciar microfone** e permita o acesso.

| Opção | Padrão | Descrição |
|---|---|---|
| `--metodo` | `hibrido` | `hibrido`, `autocorrelacao` ou `fft` |
| `--N` | `2048` | tamanho do bloco a 8 kHz (256 ms) |
| `--K` | `5` | número de medidas na mediana |
| `--limiar` | `-50` | limiar de silêncio em dBFS |
| `--clareza` | `0.85` | clareza mínima para aceitar uma nota (0,6 gerava 2% de notas falsas no ruído real) |
| `--sem-filtro` | — | desliga o filtro IIR de rede (também dá para desligar na interface) |
| `--porta` | `8765` | porta HTTP/WebSocket |
| `--host` | `127.0.0.1` | endereço do servidor |
| `--sem-navegador` | — | não abre o navegador ao iniciar |

A interface mostra a nota, o desvio em cents, o histórico dos últimos segundos e o **espectro do bloco atual**
(calculado no servidor), com os harmônicos marcados e dois avisos: **fundamental fraca** (1º harmônico mais de 6 dB
abaixo do maior) e **possível erro de oitava** (energia em ½ f0 acima de −24 dB).

O botão **Baixar registro (CSV)** salva todas as medidas da sessão (nota, f0, cents, clareza, nível, tempo de
processamento, ida e volta e nível dos dois primeiros harmônicos). Para gerar os gráficos da sessão:

```
python analise_sessao.py                                  # usa o registro_afinador*.csv mais recente de Downloads
python analise_sessao.py caminho/registro_afinador.csv    # ou um CSV específico
```

Cada sessão vai para a sua própria pasta, `resultados/sessoes/sessao_AAAA-MM-DD_HH-MM-SS/`, com:

- `registro.csv`: cópia do CSV;
- `sessao.png`: f0 e desvio ao longo do tempo, latência medida e resumo de cada nota tocada;
- `toques.csv`;
- `batidas.csv` e `batidas_resumo.csv`: por batida, o tempo até a primeira nota e até a leitura estável, a oitava no
  ataque e a oscilação.

A sessão usada no artigo está em `resultados/sessoes/sessao_2026-12-07_11-31-14/`.

## Modo offline

```
python offline.py gravacoes/violao_E2_01.wav
```

Aplica a mesma cadeia do tempo real a um arquivo e gera `_analise.csv` e `_analise.png` ao lado dele.
Formatos que não são WAV (mp3, m4a, mp4) precisam do ffmpeg instalado.

## Reproduzir os resultados

Rode nesta ordem (as figuras e tabelas vão para `resultados/figuras` e `resultados/tabelas`, CSV com `;` e vírgula decimal):

```
python avaliacao.py           # testes 1 a 9 com sinais sintéticos e gravações
python analise_pds.py         # filtros, janelas e modelo de erro (a análise 4 usa o teste 1)
python analise_gravacoes.py   # gravações reais do violão
python analise_hipotese.py    # origem da diferença entre o afinador e a FFT de 1 s
python analise_complementares.py  # força da batida, distância, celular, corpo do violão e duas notas
python analise_sessao.py      # sessão ao vivo (CSV da interface)
python resumo_final.py        # metas × resultados, latência e duas notas
```

### Testes (`avaliacao.py`)

`python avaliacao.py --testes 1,2,7` roda só alguns.

| Teste | Conteúdo |
|---|---|
| 1 | tons sintéticos de 65 a 1047 Hz com desvios de ±50 cents |
| 2 | ruído branco com SNR de 30 a −10 dB |
| 3 | gravações reais da pasta `gravacoes` (acerto de nota por bloco) |
| 4 | harmônicos fortes, fundamental fraca ou ausente e corda dedilhada (Karplus-Strong) |
| 5 | silêncio, ruído branco e rosa e zumbido de 60 Hz, com e sem filtro |
| 6 | duas notas simultâneas em cinco intervalos (só sinais sintéticos) |
| 7 | autocorrelação × FFT × híbrido para tamanhos de bloco e taxas diferentes |
| 8 | latência do processamento, da ida e volta em loopback e até a leitura estável |
| 9 | repetibilidade (20 repetições) |

### Análises de PDS (`analise_pds.py`)

`python analise_pds.py --analises 2,4` roda só algumas.

| Análise | Conteúdo | Figuras / tabelas |
|---|---|---|
| 1 | filtro de decimação FIR × IIR elíptico: magnitude, fase, atraso de grupo, resposta ao impulso e custo; aliasing sem filtro | `a1_filtro_decimacao.png`, `a1_aliasing.png`, `a1_*.csv` |
| 2 | filtro IIR de rede (passa-altas 40 Hz + notches 60/120/180 Hz): plano z, H(z) por seção, resposta em frequência, constantes de tempo, impacto nas notas | `a2_filtro_rede_iir.png`, `a2_*.csv` |
| 3 | janelas (retangular, Hann, Hamming, Blackman) e zero-padding: DTFT, vazamento e erro da FFT | `a3_janelas.png`, `a3_erro_janela_zp.png`, `a3_*.csv` |
| 4 | modelo teórico do erro da autocorrelação × erro medido no teste 1 | `a4_modelo_erro_autocorrelacao.png`, `a4_modelo_erro.csv` |

### Gravações reais (`analise_gravacoes.py`)

As cordas soltas foram gravadas com o microfone embutido de um notebook (Intel Smart Sound), no Audacity 4.0, a 48 kHz,
mono, exportadas em WAV PCM de 16 bits, a cerca de 75 cm do violão (do microfone, na borda superior da tela, até a boca do violão), com os aprimoramentos de áudio do Windows desativados.
Cada arquivo `gravacoes/violao_NOTA_BB.wav` (BB = bateria) tem cinco batidas.

| Bateria | Conteúdo |
|---|---|
| 01 | violão afinado (afinador do Google) |
| 02 | violão desafinado por acaso |
| 03 | desafinado de propósito (±20 cents, Hz anotado no app) |
| 04 | Lá a cerca de −60 cents (passa de meio semitom) |

O script separa as batidas e compara o afinador com a FFT de 1 s a 48 kHz (janela de Hann, zero-padding 8× e
interpolação parabólica) na parte estável de cada batida (0,8 a 2,0 s após o ataque) e, quando existir, com a
frequência lida no app do celular (`gravacoes/referencia.csv`, colunas `arquivo;hz_app`).
`python analise_gravacoes.py --clareza 0.6 --sem-filtro` repete a análise com outros parâmetros.

| Figura / tabela | Conteúdo |
|---|---|
| `g1_medido_vs_referencia.png`, `g0_batidas.csv`, `g0_resumo_gravacoes.csv` | desvio medido × FFT de 1 s × app, por batida |
| `g2_harmonicos.png`, `g2_*.csv` | espectro do E2 (fundamental 17 dB abaixo do 2º harmônico no ataque), peso e desvio dos harmônicos |
| `g3_acerto_ataque.png`, `g3_*.csv` | acerto de nota em função do tempo após o ataque; tipos de erro por corda |
| `g4_ruido_quarto.png`, `g4_ruido_quarto.csv` | ruído real do quarto: nível × limiar e clareza × notas falsas |
| `g5_repetibilidade.png`, `g5_repetibilidade.csv` | desvio-padrão entre as 5 batidas |
| `g6_meio_semitom.png` | corda a −60 cents exibida como a nota vizinha |
| `g7_decaimento.png`, `g7_decaimento.csv` | a nota começa mais aguda e desce enquanto o som decai |

### Teste da hipótese (`analise_hipotese.py`)

Por que o afinador difere da FFT de 1 s em −2,6 a +4,2 cents conforme a corda? Usa as mesmas gravações, em cerca de 1 minuto.

| Figura / tabela | Conteúdo |
|---|---|
| `h_hipotese.png` | previsão pela ponderação dos harmônicos × diferença observada; diferença com só a fundamental e sem filtro; fundamental × harmônicos em janelas de 0,25 s (G3 e D3) |
| `h1_*.csv` | diferença por batida e por variante do afinador |
| `h4_*.csv` | desvio de cada harmônico e ajuste dos modelos (rigidez × deslocamento da fundamental) |
| `h5_*.csv` | estabilidade da fundamental e dos harmônicos por bateria, por trecho da nota e em janelas curtas |
| `h_batimento.png`, `h6_*.csv` | batimento: envelope e frequência instantânea de cada harmônico (transformada de Hilbert); a fundamental do G3 é a soma de duas componentes a ~1 Hz |

### Testes complementares (`analise_complementares.py`)

Gravações em `gravacoes/complementares/`, nas mesmas condições (75 cm), sem normalizar o áudio:

| Arquivos | Teste |
|---|---|
| `violao_E2_fraca`, `violao_E2_75cm`, `violao_E2_forte`, `violao_A2_fraca`, `violao_A2_forte` | força da batida (fraca, média, forte) |
| `violao_E2_124cm` | distância (o microfone é fixo na tela, então só foi possível afastar) |
| `celular_E2_75cm` | outro microfone: celular, Gravador de Voz Fácil, microfone principal não processado, WAV 48 kHz, sem filtros |
| `corpo_cavalete` | batidas leves no cavalete com as cordas abafadas (ressonâncias do corpo) |
| `duas_E2A2`, `duas_G3B3`, `duas_E2E4` | duas cordas soltas ao mesmo tempo |

| Figura / tabela | Conteúdo |
|---|---|
| `x_complementares.png` | fundamental × 2º harmônico, erro de oitava e subida inicial por condição; espectro do corpo; duas notas |
| `x1_*.csv` | métricas por batida e por condição |
| `x2_ressonancias_corpo.csv` | picos de ressonância do corpo e quanto decaem em 1 s |
| `x3_duas_notas_reais.csv` | o que o afinador exibe com duas cordas juntas, no ataque e na parte estável |
| `x4_evolucao_fundamental.csv` | fundamental − 2º harmônico a cada 0,1 s após o ataque e instante da leitura estável, por força da batida |

### Resumo final (`resumo_final.py`)

Use depois dos scripts acima; usa a sessão ao vivo mais recente de `resultados/sessoes`.

| Figura / tabela | Conteúdo |
|---|---|
| `metas_x_resultados.png`, `metas_x_resultados.csv` | metas da ficha e metas complementares da equipe, com o resultado medido e a situação |
| `latencia.png` | orçamento de latência, ida e volta e processamento na sessão ao vivo e tempo até a leitura por corda |
| `duas_notas.png` | o que cada método mostra com duas notas simultâneas (teste 6) |

## Estrutura do repositório

```
pds.py, servidor.py         núcleo de PDS e servidor HTTP/WebSocket
web/index.html              interface (captura, medidor, espectro, histórico, registro CSV)
offline.py, sinais.py       análise de arquivos e geração de sinais de teste
avaliacao.py, analise_*.py  testes e análises
resumo_final.py             metas × resultados, latência e duas notas
cliente_teste.py            cliente WebSocket usado no teste de latência
gravacoes/                  19 gravações de violão (WAV), referencia.csv e complementares/ (11 gravações)
resultados/                 figuras, tabelas e sessões ao vivo
artigo/                     artigo em LaTeX (main.tex, referencias.bib, figuras/) e PDF
MUDANCAS_DE_ESCOPO.md       o que mudou em relação à proposta e por quê
```

| Arquivo | Função |
|---|---|
| `pds.py` | cadeia de PDS: DC, reamostragem, filtro IIR de rede, RMS, autocorrelação normalizada, FFT, híbrido, nota e cents |
| `servidor.py` | servidor HTTP + WebSocket (só biblioteca padrão + NumPy/SciPy) |
| `web/index.html` | interface: captura com Web Audio API, medidor, espectro e histórico |
| `offline.py` | análise de arquivos de áudio |
| `sinais.py` | geração de sinais de teste |
| `avaliacao.py` | bateria de testes 1 a 9 |
| `analise_pds.py` | análises dos filtros, janelas e modelo de erro |
| `analise_gravacoes.py` | análise das gravações reais do violão |
| `analise_hipotese.py` | origem da diferença entre o afinador e a FFT de 1 s |
| `analise_complementares.py` | força da batida, distância, celular, ressonâncias do corpo e duas notas reais |
| `analise_sessao.py` | gráficos e tempos por batida de uma sessão ao vivo |
| `resumo_final.py` | metas × resultados, latência e duas notas |
| `cliente_teste.py` | cliente WebSocket usado no teste de latência |

## Limitações conhecidas

- Erro de oitava no ataque das cordas graves (E2), onde a fundamental chega fraca.
- Com duas notas simultâneas, o estimador sozinho escolhe uma delas ou erra (teste sintético); no sistema completo, a clareza
  mínima faz o afinador exibir "Sem nota definida" na maioria dos blocos (4ª e 3ª maior no violão).
- Uma corda desafinada mais de meio semitom aparece como a nota vizinha.
- O servidor atende só em `localhost`, porque os navegadores exigem HTTPS para liberar o microfone em outros endereços.
- Validação feita com um único violão e um ambiente; o celular só foi usado nos testes complementares, e distâncias
  menores que 75 cm não foram testadas.
- O limiar fixo de −50 dBFS depende do ganho de entrada: com o celular, 33% dos blocos da parte estável ficaram abaixo dele.
