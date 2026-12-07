# Mudanças de escopo em relação à ficha de proposta

O enunciado do projeto permite ajustar o escopo cadastrado, desde que as mudanças relevantes sejam documentadas.
Este arquivo lista o que mudou entre a ficha entregue e o sistema final, com o motivo e o dado que sustenta cada
decisão. A mesma lista está na Seção VI e na Tabela V do artigo.

## Retirado ou reduzido

| Item | Ficha | Implementado | Motivo e evidência |
|---|---|---|---|
| Fontes sonoras | violão, voz, flauta e tons sintéticos | violão e tons sintéticos | Prazo e foco na análise, pedido pelo professor na avaliação da ficha ("focar na análise: erros, desempenho, latência, limitações"). As seis cordas soltas do violão cobrem de 82 a 330 Hz com repetição controlada; a faixa aguda até 1047 Hz é coberta pelos tons sintéticos (teste 1). |
| Teste 6 (duas notas) | duas senoides simultâneas | sinais sintéticos (estimador sozinho) + três pares de cordas no violão (sistema completo) | O teste sintético mostra que o estimador escolhe uma nota ou uma frequência errada; no violão, a clareza mínima de 0,85 faz o afinador exibir "Sem nota definida" em 84 a 100% dos blocos na 4ª e na 3ª maior, e com E2+E4 ele lê E2. |
| Testes complementares | não previstos | força da batida (E2 e A2), distância (75 e 124 cm), celular como segundo microfone e batidas no cavalete | Caracterizar a aquisição (amplitude, saturação, posição) e testar as hipóteses: batidas fortes começam até 29 cents acima (tensão da corda); a fundamental fraca no ataque aparece também no celular (vem do violão); o corpo ressoa em 109–126 e 170 Hz, perto do A2 mas não do G3. |

## Acrescentado

| Item | Ficha | Implementado | Motivo e evidência |
|---|---|---|---|
| Filtro IIR de rede | não previsto | passa-altas Butterworth de 2ª ordem em 40 Hz + notches (Q = 30) em 60, 120 e 180 Hz, com chave liga/desliga na interface e `--sem-filtro` no servidor | Com zumbido de rede simulado, as notas falsas caem de 100% para 0% a partir de −50 dBFS (teste 5). Custo: até 1,4 dB de atenuação nas notas vizinhas dos notches e erro máximo do teste 1 de 0,002 para 0,97 cent (ainda abaixo da meta de 5 cents); o buffer guarda 0,8 s a mais de sinal para o transitório do filtro, sem aumentar a latência. Nas gravações reais o efeito foi desprezível (acerto de 92,6% para 93,0%), porque o ambiente tinha pouco zumbido. |
| Referências de comparação | "frequência de referência conhecida" | FFT de 1 s a 48 kHz (Hann, zero-padding 8×, interpolação parabólica) e afinadores comerciais (Google e Cifra Club) | Os apps usados mostram 0,1 Hz (até 2 cents no Mi grave) e usam métodos desconhecidos; a FFT longa é independente do afinador e muito mais precisa. |
| Medição na parte estável | não prevista | nas gravações, medidas entre 0,8 e 2,0 s após o ataque | No ataque, o Mi grave tem 44% de acerto (erro de oitava) e fica até 21 cents acima da parte estável (`g3_acerto_ataque`, `g7_decaimento`). |
| Visualização | medidor, nota, Hz, histórico | também espectro do bloco com harmônicos, avisos de "fundamental fraca" e "possível erro de oitava", e gráficos da sessão a partir do CSV (`analise_sessao.py`) | Mostrar ao usuário a causa dos erros e medir a latência real no navegador. |
| Análises teóricas | não detalhadas | filtro de decimação FIR × IIR, aliasing, filtro de rede (polos, zeros, resposta), janelas × zero-padding, modelo de erro da autocorrelação (`analise_pds.py`) | Fundamentar cada parâmetro com dados (critério A2 da rubrica). |

## Alterado

| Item | Ficha | Implementado | Motivo e evidência |
|---|---|---|---|
| Clareza mínima | critério de confiança sem valor definido (0,6 na primeira versão do código) | 0,85 (padrão do servidor; `--clareza` para mudar) | Ruído real do quarto: notas falsas de 2,0% para 0%, sem perder nenhum bloco de nota (`g4_ruido_quarto`). |
| Teste 2 (ruído branco) | SNR de 30, 20, 10 e 0 dB | SNR de 30 a −10 dB | Mostrar onde o método degrada (18% de falhas a −10 dB). |
| Teste 5 (silêncio e ruído) | silêncio e ruído de sala | ruído branco, rosa e zumbido de rede simulados, com e sem filtro, + ruído real do quarto | Cobrir o principal ruído tonal e medir o ambiente real. |
| Teste 9 (repetibilidade) | mesma nota tocada 20 vezes | 20 repetições sintéticas + 5 batidas por corda em 3 baterias reais | Mais cordas e condições, com o mesmo critério (≤ 2 cents). |
| Teste 3 (gravações) | gravações das cordas do violão, voz e flauta | 4 baterias de violão: afinado, desafinado por acaso, desafinado ±20 cents e Lá a −60 cents (95 batidas) | Testar também a medida do desvio, e não só o reconhecimento da nota. |

## Mantido como na ficha

Arquitetura (navegador com Web Audio API → WebSocket → servidor Python), captura a 44,1/48 kHz, processamento
a 8 kHz (16 kHz comparado no teste 7), bloco de 2048 amostras (256 ms), atualização a cada 64 ms, autocorrelação
normalizada, FFT com janela de Hann e zero-padding, método híbrido, nota MIDI e desvio em cents, tolerância de
±5 cents, mediana das últimas 5 medidas, e as metas de erro, acerto, latência e repetibilidade.

## Limitações conhecidas (não são mudanças, mas afetam o que foi prometido)

- O servidor atende só em `localhost`, sem HTTPS; por isso o microfone não pode ser usado de um celular.
- Erro de oitava no ataque da corda Mi grave (19,8% dos blocos), por causa da fundamental captada 17 dB abaixo
  do segundo harmônico pelo microfone do notebook.
- Validação real com um só violão, um só microfone e um só ambiente.
