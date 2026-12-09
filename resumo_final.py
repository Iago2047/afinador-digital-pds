"""Resumo final: metas da ficha × resultados, latência e duas notas.

Junta as tabelas geradas por avaliacao.py, analise_gravacoes.py e (se houver) analise_sessao.py.
Rode os três antes:
    python avaliacao.py
    python analise_gravacoes.py
    python resumo_final.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PASTA = Path(__file__).parent / "resultados"
TAB = PASTA / "tabelas"
FIG = PASTA / "figuras"
HOP_MS, MEIA_JANELA_MS = 64, 128
COR_STATUS = {"atendida": "#d7f2df", "parcial": "#fff1c9", "não atendida": "#fbd5d5"}
plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 200, "font.size": 10, "axes.grid": True, "grid.alpha": 0.3})


def ler(nome):
    """Lê uma tabela já gerada em resultados/tabelas."""
    caminho = TAB / f"{nome}.csv"
    if not caminho.exists():
        raise SystemExit(f"falta {caminho.name}: rode avaliacao.py e analise_gravacoes.py antes")
    return pd.read_csv(caminho, sep=";", decimal=",")


def ultima_sessao():
    """Pasta da sessão ao vivo mais recente em resultados/sessoes, se houver."""
    regs = sorted((PASTA / "sessoes").glob("sessao_*/registro.csv"))
    if not regs:
        return None, None
    df = pd.read_csv(regs[-1], sep=";")
    for c in ("rtt_ms", "t_proc_ms"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return regs[-1].parent.name, df


def fmt(v, casas=1):
    """Formata número com vírgula decimal."""
    return f"{v:.{casas}f}".replace(".", ",")


def metas():
    """Tabela e figura: cada meta da ficha, o valor obtido e se foi cumprida."""
    t1, t4, t8 = ler("t1_tons_sinteticos"), ler("t4_harmonicos"), ler("t8_latencia")
    bat, tipos, ruido, rep = ler("g0_batidas"), ler("g3_tipos_de_erro"), ler("g4_ruido_quarto"), ler("g5_repetibilidade")
    nome_sessao, sessao = ultima_sessao()

    h1 = t1[t1.metodo == "Híbrido"].iloc[0]
    dif = bat.dif_afinador_fft.abs()
    todas = tipos[tipos.corda == "todas"].iloc[0]
    e2 = tipos[tipos.corda == "E2"].iloc[0]
    oit_sint = t4[t4.metodo == "Híbrido"]["erro_oitava_%"].max()
    fp = ruido.set_index("clareza_min")["notas_falsas_%"]
    if sessao is not None:
        rede, proc, origem = sessao.rtt_ms.median(), sessao.t_proc_ms.median(), f"sessão ao vivo ({nome_sessao})"
    else:
        rede = t8[t8.etapa.str.startswith("ida e volta")].media_ms.iloc[0]
        proc = t8[t8.etapa.str.startswith("processamento") & (t8.metodo == "Híbrido")].media_ms.iloc[0]
        origem = "loopback (teste 8)"

    def status(ok, parcial=False):
        return "atendida" if ok else "parcial" if parcial else "não atendida"

    # metas escritas na ficha de proposta: erro máximo <= 5 cents, acerto >= 95% nas gravações reais e
    # latência mediana do pipeline < 100 ms; as outras três foram acrescentadas pela equipe
    pior = bat.loc[dif.idxmax(), "corda"]
    linhas = [
        ("ficha", "Erro máximo ≤ 5 ¢ — tons sintéticos (teste 1)", f"{fmt(h1.erro_max, 2)} ¢ (híbrido, 65–1047 Hz)", status(h1.erro_max <= 5)),
        ("ficha", "Erro máximo ≤ 5 ¢ — gravações reais (afinador × FFT de 1 s)",
         f"mediana {fmt(dif.median())} ¢; {fmt(100 * (dif <= 5).mean(), 0)}% das {len(dif)} batidas ≤ 5 ¢; máx. {fmt(dif.max())} ¢ ({pior})",
         status(dif.max() <= 5, (dif <= 5).mean() >= 0.9)),
        ("ficha", "Acerto de nota ≥ 95% nas gravações reais (teste 3)",
         f"{fmt(todas['nota certa'])}% dos blocos; Mi grave {fmt(e2['nota certa'])}%",
         "atendida" if e2["nota certa"] >= 95 else "atendida no total" if todas["nota certa"] >= 95 else "parcial"),
        ("ficha", "Latência mediana do pipeline < 100 ms (teste 8)",
         f"ida e volta {fmt(rede)} ms (inclui {fmt(proc)} ms de processamento); percebida ≈ {fmt(rede + HOP_MS + MEIA_JANELA_MS, 0)} ms com bloco e janela",
         status(rede < 100, True)),
        ("equipe", "Erro de oitava ≤ 5% (teste 4)",
         f"real {fmt(todas['erro de oitava'])}% (Mi grave {fmt(e2['erro de oitava'])}%); sintético {'0%' if oit_sint == 0 else '≤ ' + fmt(oit_sint) + '%'}",
         status(e2["erro de oitava"] <= 5, todas["erro de oitava"] <= 5)),
        ("equipe", "Notas falsas no silêncio e ruído ≤ 1% (teste 5)",
         f"ruído real do quarto: {fmt(fp.get(0.85, np.nan))}% com clareza 0,85 ({fmt(fp.get(0.6, np.nan))}% com 0,6)",
         status(fp.get(0.85, 100) <= 1)),
        ("equipe", "Repetibilidade ≤ 2 ¢ entre batidas (teste 9)", f"desvio-padrão máximo {fmt(rep.desvio_padrao.max(), 2)} ¢ (gravações reais)",
         status(rep.desvio_padrao.max() <= 2)),
    ]
    df = pd.DataFrame(linhas, columns=["origem", "meta", "resultado", "situação"])
    df.to_csv(TAB / "metas_x_resultados.csv", index=False, sep=";")
    print("\n[metas_x_resultados]\n" + df.to_string(index=False))
    print(f"\nlatência: {origem}")

    # na figura, os textos longos quebram em linhas e cada linha da tabela cresce conforme o necessário
    import textwrap
    larguras = [8, 40, 62, 18]  # caracteres por linha em cada coluna
    texto = [["\n".join(textwrap.wrap(str(v), larguras[j])) for j, v in enumerate(linha)] for linha in df.values]
    linhas_por_linha = [max(t.count("\n") + 1 for t in linha) for linha in texto]
    altura_linha = 0.24
    fig, ax = plt.subplots(figsize=(12.5, altura_linha * (sum(linhas_por_linha) + 1) + 1.2))
    ax.axis("off")
    tab = ax.table(cellText=texto, colLabels=df.columns, loc="upper center", cellLoc="left", colLoc="left",
                   colWidths=[0.07, 0.30, 0.47, 0.16])
    tab.auto_set_font_size(False)
    tab.set_fontsize(9.5)
    base = 1 / (sum(linhas_por_linha) + 1.6)
    for (i, j), c in tab.get_celld().items():
        c.set_height(base * (1.3 if i == 0 else linhas_por_linha[i - 1] + 0.3))
        c.set_edgecolor("#cccccc")
        if i == 0:
            c.set_text_props(weight="bold")
            c.set_facecolor("#eeeeee")
        elif j == 3:
            c.set_facecolor(COR_STATUS.get(df.iloc[i - 1, 3], "#fff3cd"))
    ax.set_title("Metas × resultados medidos (origem: ficha de proposta ou equipe)", fontsize=12, pad=4)
    fig.tight_layout()
    fig.savefig(FIG / "metas_x_resultados.png", bbox_inches="tight")
    plt.close(fig)
    return rede, proc, origem, sessao


def latencia(rede, proc, origem, sessao):
    """Figura da latência: orçamento (bloco + meia janela + ida e volta), tempos medidos e, se houver sessão,
    o tempo até a leitura estável por corda.

    A ida e volta medida no navegador já inclui o processamento no servidor (o servidor processa antes de
    responder), por isso a rede pura é a ida e volta menos o processamento.
    """
    t8 = ler("t8_latencia")
    estab = t8[t8.etapa.str.startswith("do início")]
    nome_sessao, _ = ultima_sessao()
    arq_bat = PASTA / "sessoes" / nome_sessao / "batidas.csv" if nome_sessao else None
    bat = pd.read_csv(arq_bat, sep=";", decimal=",") if arq_bat is not None and arq_bat.exists() else None

    comp = [("acúmulo de um bloco de envio", HOP_MS, "#9ecae1"),
            ("meia janela de análise (N/2)", MEIA_JANELA_MS, "#4292c6"),
            ("rede (WebSocket, ida e volta)", max(rede - proc, 0), "#fd8d3c"),
            ("processamento no servidor", proc, "#d94801")]
    ncol = 3 if bat is not None else 2
    fig, axs = plt.subplots(1, ncol, figsize=(5.2 * ncol, 4.4), gridspec_kw={"width_ratios": [1.4] + [1] * (ncol - 1)})
    ax = axs[0]
    x0 = 0
    for nome, v, cor in comp:
        ax.barh(0, v, left=x0, color=cor, edgecolor="white", label=f"{nome}: {fmt(v)} ms")
        x0 += v
    ax.axvline(100, color="k", ls="--", lw=1)
    ax.text(102, -0.55, "100 ms", fontsize=8)
    ax.text(x0 + 3, 0, f"≈ {fmt(x0, 0)} ms", va="center", fontsize=10, weight="bold")
    if len(estab):
        ax.barh(-1, estab.media_ms.iloc[0], color="#74c476", label=f"tom sintético: início até leitura estável (média) {fmt(estab.media_ms.iloc[0], 0)} ms")
    ax.set_yticks([0, -1] if len(estab) else [0])
    ax.set_yticklabels(["orçamento", "sintético"] if len(estab) else ["orçamento"])
    ax.set_xlim(0, x0 * 1.3)
    ax.set_xlabel("ms")
    ax.set_title("Orçamento de latência: a janela de análise domina")
    ax.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(0.0, -0.18), ncol=1, frameon=False)

    ax = axs[1]
    if sessao is not None:
        bins = np.linspace(0, max(sessao.rtt_ms.quantile(0.99), sessao.t_proc_ms.quantile(0.99)) * 1.1, 35)
        ax.hist(sessao.rtt_ms.dropna(), bins=bins, color="#fd8d3c", alpha=0.75, label=f"ida e volta (mediana {fmt(sessao.rtt_ms.median())} ms)")
        ax.hist(sessao.t_proc_ms.dropna(), bins=bins, color="#d94801", alpha=0.75, label=f"processamento (mediana {fmt(sessao.t_proc_ms.median())} ms)")
        ax.set_xlabel("ms")
        ax.set_ylabel("Blocos")
        ax.legend(fontsize=7.5)
        ax.set_title(f"Sessão ao vivo ({len(sessao)} blocos)")
    else:
        r = t8[~t8.etapa.str.startswith("do início")]
        rot = [f"{e.split(' (')[0]}\n{m}" for e, m in zip(r.etapa, r.metodo)]
        ax.barh(range(len(r)), r.media_ms, xerr=[np.zeros(len(r)), r.p95_ms - r.media_ms], color="#fd8d3c", capsize=3)
        ax.set_yticks(range(len(r)))
        ax.set_yticklabels(rot, fontsize=7)
        ax.set_xlabel("ms (média e p95)")
        ax.set_title("Medido em loopback (teste 8)")

    if bat is not None:
        ax = axs[2]
        ordem = [c for c in ["E2", "A2", "D3", "G3", "B3", "E4"] if c in set(bat.corda)]
        for k, c in enumerate(ordem):
            g = bat[bat.corda == c]
            ax.plot(g.leitura_estavel_ms, np.full(len(g), k) + 0.12, "o", color="#2ca02c", ms=5, alpha=0.8,
                    label="leitura estável (±5 ¢)" if k == 0 else None)
            p = g[g.primeira_nota_ms > 0]
            ax.plot(p.primeira_nota_ms, np.full(len(p), k) - 0.12, "s", color="#7f7f7f", ms=4, alpha=0.8,
                    label="primeira nota exibida" if k == 0 else None)
            ax.text(g.leitura_estavel_ms.median(), k - 0.3, f"mediana {g.leitura_estavel_ms.median():.0f}", fontsize=7, ha="center", color="#2ca02c")
        ax.set_yticks(range(len(ordem)))
        ax.set_yticklabels(ordem)
        ax.set_xlim(0, bat.leitura_estavel_ms.max() * 1.12)
        ax.set_ylim(len(ordem) - 0.5, -0.75)
        ax.set_xlabel("ms desde o primeiro bloco com o som da batida")
        ax.set_title("Sessão ao vivo: tempo até a leitura, por corda")
        ax.legend(fontsize=7.5, loc="lower right")
    fig.suptitle(f"Latência — medidas: {origem}")
    fig.tight_layout()
    fig.savefig(FIG / "latencia.png", bbox_inches="tight")
    plt.close(fig)


def duas_notas():
    """Figura: o que o afinador mostra com duas notas simultâneas."""
    t6 = ler("t6_duas_notas")
    cats = [c for c in ["nota grave", "nota aguda", "oitava abaixo", "outra frequência"] if c in t6]
    cores = {"nota grave": "#1f77b4", "nota aguda": "#ff7f0e", "oitava abaixo": "#d62728", "outra frequência": "#7f7f7f"}
    t6 = t6.copy()
    t6["rotulo"] = t6.intervalo + " · " + t6.metodo
    fig, ax = plt.subplots(figsize=(9, 0.32 * len(t6) + 1.4))
    esq = np.zeros(len(t6))
    for c in cats:
        ax.barh(range(len(t6)), t6[c], left=esq, color=cores[c], label=c)
        esq += t6[c].values
    ax.set_yticks(range(len(t6)))
    ax.set_yticklabels(t6.rotulo, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Resultado (%)")
    ax.set_title("Duas notas simultâneas (teste 6): o afinador escolhe uma nota, ou erra, sem avisar")
    ax.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.07), frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "duas_notas.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    rede, proc, origem, sessao = metas()
    latencia(rede, proc, origem, sessao)
    duas_notas()
    print("\nfiguras: metas_x_resultados.png, latencia.png, duas_notas.png")
