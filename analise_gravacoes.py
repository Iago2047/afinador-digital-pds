"""Análise das gravações reais do violão.

Lê os arquivos gravacoes/violao_NOTA_BB.wav (BB = número da bateria), separa as batidas pelo
envelope de energia e compara o afinador com duas referências:
  * FFT longa: 1 s de sinal a 48 kHz, janela de Hann, zero-padding 8x e interpolação parabólica
    do pico da fundamental (resolução muito maior que a do bloco de 256 ms do afinador);
  * app de celular: frequência lida no app antes da gravação (gravacoes/referencia.csv, opcional).

Uso:
    python analise_gravacoes.py
    python analise_gravacoes.py --clareza 0.85 --sem-filtro
"""
import argparse
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from offline import ler_audio
from pds import Afinador, frequencia_para_nota

PASTA = Path(__file__).parent / "resultados"
TAB = PASTA / "tabelas"
FIG = PASTA / "figuras"
CORDAS = {"E2": 82.4069, "A2": 110.0, "D3": 146.832, "G3": 195.998, "B3": 246.942, "E4": 329.628}
ORDEM = list(CORDAS)
COR = {"E2": "#d62728", "A2": "#ff7f0e", "D3": "#bcbd22", "G3": "#2ca02c", "B3": "#1f77b4", "E4": "#9467bd"}
BATERIA = {"01": "afinado", "02": "desafinado por acaso", "03": "desafinado ±20 ¢", "04": "Lá a −60 ¢"}
MARCA = {"01": "o", "02": "s", "03": "^", "04": "D"}
INICIO_ESTAVEL, FIM_ESTAVEL = 0.8, 2.0      # parte estável da batida (s após o ataque; antes de 0,8 s há erros de oitava no E2)

plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 200, "font.size": 10, "axes.grid": True, "grid.alpha": 0.3})


def salvar(df, nome):
    """Salva a tabela em resultados/gravacoes (CSV com ; e vírgula decimal)."""
    df.to_csv(TAB / f"{nome}.csv", index=False, sep=";", decimal=",", float_format="%.4f")
    print(f"\n[{nome}]\n" + df.to_string(index=False, float_format=lambda v: f"{v:.2f}"))


def cents(f, fref):
    """Diferença em cents entre f e fref."""
    return 1200 * np.log2(f / fref)


def ataques(x, fs, subida_db=12, intervalo_min=1.5):
    """Detecta o início de cada batida: o envelope (blocos de 20 ms) sobe mais de 12 dB."""
    b = int(0.02 * fs)
    env = np.array([np.sqrt(np.mean(x[i:i + b] ** 2)) for i in range(0, len(x) - b, b)])
    db = 20 * np.log10(env + 1e-9)
    t = []
    for i in range(1, len(db)):
        if db[i] - db[max(0, i - 5):i].min() > subida_db and (not t or i * b / fs - t[-1] > intervalo_min):
            t.append(i * b / fs)
    return t


def espectro_longo(seg, fs, zp=8):
    """Espectro do trecho com janela de Hann e zero-padding zp vezes (referência de alta resolução)."""
    seg = seg - seg.mean()
    n = zp * len(seg)
    X = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n))
    return np.fft.rfftfreq(n, 1 / fs), X


def pico(f, X, alvo, tol=0.03):
    """Frequência do maior pico perto de alvo (±tol), refinada por interpolação parabólica."""
    s = np.where((f > alvo * (1 - tol)) & (f < alvo * (1 + tol)))[0]
    i = s[np.argmax(X[s])]
    a, b, c = np.log(X[i - 1:i + 2] + 1e-20)
    d = 0.5 * (a - c) / (a - 2 * b + c)
    return (i + d) * (f[1] - f[0]), X[i]


def ler_gravacoes(pasta):
    """Lista os arquivos violao_NOTA_BB.wav e a corda esperada de cada um."""
    arqs = []
    for a in sorted(Path(pasta).glob("violao_*.wav")):
        m = re.fullmatch(r"violao_([A-G]#?\d)_(\d+)", a.stem)
        if m and m.group(1) in CORDAS:
            arqs.append((a, m.group(1), m.group(2)))
    return arqs


def ler_referencia(pasta):
    """Lê referencia.csv (frequência mostrada por um afinador de celular, quando houver)."""
    caminho = Path(pasta) / "referencia.csv"
    if not caminho.exists():
        return {}
    df = pd.read_csv(caminho, sep=";", decimal=",")
    return dict(zip(df.arquivo, df.hz_app))


def processar_arquivo(caminho, args):
    """Roda o afinador no arquivo em passos de 64 ms e devolve o sinal e a tabela de blocos."""
    fs, x = ler_audio(caminho)
    af = Afinador(clareza_min=args.clareza, filtro=not args.sem_filtro)
    hop = int(round(fs * 0.064))
    jan, ini = af.amostras_necessarias(fs), af.amostras_necessarias(fs, completo=False)
    blocos = []
    for i in range(ini, len(x) + 1, hop):
        r = af.processar(x[max(0, i - jan):i], fs)
        blocos.append({"t": i / fs, **{k: r.get(k) for k in ("estado", "nota", "f0", "f0_estavel", "cents", "clareza", "rms_db")}})
    return fs, x, pd.DataFrame(blocos)


def analisar_batidas(arqs, ref_app, args):
    """Para cada batida: leitura do afinador no trecho estável e referência pela FFT de 1 s."""
    linhas, blocos_todos, sinais = [], [], {}
    for caminho, corda, bat in arqs:
        fs, x, bl = processar_arquivo(caminho, args)
        sinais[caminho.name] = (fs, x)
        t_at = ataques(x, fs)
        fnom = CORDAS[corda]
        for k, t0 in enumerate(t_at):
            t1 = t_at[k + 1] if k + 1 < len(t_at) else len(x) / fs
            if t0 + FIM_ESTAVEL > len(x) / fs:
                continue
            b = bl[(bl.t >= t0) & (bl.t < t1)].copy()
            # referência independente do afinador: pico da fundamental procurado perto da corda nominal (±75 cents)
            f, X = espectro_longo(x[int((t0 + INICIO_ESTAVEL) * fs):int((t0 + INICIO_ESTAVEL + 1.0) * fs)], fs)
            f_fft, _ = pico(f, X, fnom, tol=0.045)
            nota_ref = frequencia_para_nota(f_fft)[0]
            b["t_ataque"] = b.t - t0
            b["arquivo"], b["corda"], b["bateria"], b["batida"], b["nota_ref"] = caminho.name, corda, bat, k + 1, nota_ref
            blocos_todos.append(b)
            notas = b[b.estado == "nota"]
            est = notas[(notas.t_ataque >= INICIO_ESTAVEL) & (notas.t_ataque <= FIM_ESTAVEL)]
            perto = est[np.abs(cents(est.f0_estavel.astype(float), f_fft)) < 100]
            if perto.empty:
                continue
            f_af = float(np.median(perto.f0_estavel))
            hz = ref_app.get(caminho.name)
            linhas.append({"arquivo": caminho.name, "corda": corda, "bateria": bat, "batida": k + 1,
                           "nota_ref": nota_ref, "f0_afinador_hz": f_af, "f0_fft1s_hz": f_fft,
                           "cents_afinador": cents(f_af, fnom), "cents_fft1s": cents(f_fft, fnom),
                           "dif_afinador_fft": cents(f_af, f_fft),
                           "cents_app": cents(hz, fnom) if hz else np.nan,
                           "acerto_batida_%": 100 * np.mean(notas.nota == nota_ref) if len(notas) else np.nan,
                           "acerto_estavel_%": 100 * np.mean(est.nota == nota_ref) if len(est) else np.nan})
    return pd.DataFrame(linhas), pd.concat(blocos_todos, ignore_index=True), sinais


def fig_medido_referencia(bat):
    """Figura: afinador x referência FFT, por corda."""
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axs[0]
    lim = [min(bat.cents_fft1s.min(), bat.cents_afinador.min()) - 6, max(bat.cents_fft1s.max(), bat.cents_afinador.max()) + 6]
    ax.plot(lim, lim, "k-", lw=0.8)
    ax.fill_between(lim, [lim[0] - 5, lim[1] - 5], [lim[0] + 5, lim[1] + 5], color="#2ca02c", alpha=0.08, label="±5 cents")
    for (corda, b), g in bat.groupby(["corda", "bateria"]):
        ax.plot(g.cents_fft1s, g.cents_afinador, MARCA.get(b, "o"), color=COR[corda], ms=5, mfc="none" if b == "02" else COR[corda],
                alpha=0.85)
    app = bat.dropna(subset=["cents_app"]).groupby("arquivo").agg(corda=("corda", "first"), app=("cents_app", "first"),
                                                                    af=("cents_afinador", "median"))
    ax.plot(app.app, app.af, "*", color="k", ms=11, mfc="none", label="app (referência do celular)")
    for c in ORDEM:
        ax.plot([], [], "o", color=COR[c], label=c)
    for b, nome in BATERIA.items():
        if b in bat.bateria.values:
            ax.plot([], [], MARCA[b], color="#666", label=nome)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Referência: FFT de 1 s a 48 kHz (cents em relação à corda)")
    ax.set_ylabel("Afinador (cents em relação à corda)")
    ax.set_title("Desvio medido × referência (cada ponto = uma batida)")
    ax.legend(fontsize=7, ncol=2, loc="upper left")
    ax = axs[1]
    for i, c in enumerate(ORDEM):
        d = bat[bat.corda == c].dif_afinador_fft
        ax.plot(i + np.random.default_rng(i).uniform(-0.18, 0.18, len(d)), d, "o", color=COR[c], ms=4, alpha=0.75)
        ax.plot([i - 0.3, i + 0.3], [d.median()] * 2, "k-", lw=2)
    ax.axhspan(-5, 5, color="#2ca02c", alpha=0.08)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(len(ORDEM)))
    ax.set_xticklabels(ORDEM)
    ax.set_ylabel("Afinador − FFT de 1 s (cents)")
    ax.set_title("Diferença por corda (traço = mediana)")
    fig.suptitle("Gravações reais — o afinador acompanha a referência em todas as baterias")
    fig.tight_layout()
    fig.savefig(FIG / "g1_medido_vs_referencia.png")
    plt.close(fig)


def fig_harmonicos(bat, sinais):
    """Figura: nível da fundamental em relação ao 2º harmônico no ataque e no trecho estável."""
    linhas = []
    afin = bat[bat.bateria == bat.bateria.min()]
    for _, r in afin.iterrows():
        fs, x = sinais[r.arquivo]
        t0 = ataques(x, fs)[r.batida - 1]
        f, X = espectro_longo(x[int((t0 + INICIO_ESTAVEL) * fs):int((t0 + INICIO_ESTAVEL + 1.0) * fs)], fs)
        f1 = r.f0_fft1s_hz
        for h in range(1, 6):
            fh, a = pico(f, X, h * f1, tol=0.01)
            linhas.append({"corda": r.corda, "batida": r.batida, "harmonico": h, "amplitude": a,
                           "cents_fh_sobre_h": cents(fh / h, CORDAS[r.corda])})
    df = pd.DataFrame(linhas)
    df["amp_rel"] = df.amplitude / df.groupby(["corda", "batida"]).amplitude.transform("max")
    res = df.groupby(["corda", "harmonico"]).agg(amp_rel=("amp_rel", "mean"), cents=("cents_fh_sobre_h", "mean")).reset_index()
    res["dif_fundamental"] = res.cents - res.groupby("corda").cents.transform("first")
    salvar(res.pivot(index="corda", columns="harmonico", values="amp_rel").reindex(ORDEM).reset_index(), "g2_amplitude_harmonicos")
    salvar(res.pivot(index="corda", columns="harmonico", values="dif_fundamental").reindex(ORDEM).reset_index(), "g2_desvio_harmonicos")

    fig, axs = plt.subplots(1, 3, figsize=(13, 3.9))
    r = afin[afin.corda == "E2"].iloc[0]
    fs, x = sinais[r.arquivo]
    t0 = ataques(x, fs)[r.batida - 1]
    for (a, b), cor, rot in [((0.8, 1.8), "#9a9a9a", "parte estável (0,8–1,8 s)"), ((0.2, 0.7), "#d62728", "ataque (0,2–0,7 s)")]:
        f, X = espectro_longo(x[int((t0 + a) * fs):int((t0 + b) * fs)], fs)
        ref = pico(f, X, 2 * r.f0_fft1s_hz, tol=0.01)[1]
        axs[0].plot(f, 20 * np.log10(X / ref + 1e-9), color=cor, lw=1.0, label=rot)
    for h in range(1, 7):
        axs[0].axvline(h * r.f0_fft1s_hz, color="#999", ls=":", lw=1)
        axs[0].text(h * r.f0_fft1s_hz + 4, 6, f"{h}º", color="#666", fontsize=8)
    axs[0].set_xlim(0, 550)
    axs[0].set_ylim(-60, 12)
    axs[0].set_xlabel("Frequência (Hz)")
    axs[0].set_ylabel("Magnitude rel. ao 2º harmônico (dB)")
    axs[0].set_title("Mi grave (E2): fundamental fraca no ataque")
    axs[0].legend(fontsize=7, loc="lower right", framealpha=0.95)
    axs[0].annotate("−17 dB", (r.f0_fft1s_hz, -17), xytext=(25, -8), textcoords="offset points", fontsize=8, color="#d62728",
                    arrowprops=dict(arrowstyle="->", color="#d62728", lw=0.8))
    larg = 0.13
    for i, c in enumerate(ORDEM):
        g = res[res.corda == c]
        axs[1].bar(g.harmonico + (i - 2.5) * larg, g.amp_rel, larg, color=COR[c], label=c)
        axs[2].plot(g.harmonico, g.dif_fundamental, "o-", color=COR[c], label=c)
    axs[1].set_xlabel("Harmônico")
    axs[1].set_ylabel("Amplitude relativa ao maior")
    axs[1].set_title("Peso de cada harmônico (microfone do notebook)")
    axs[1].legend(fontsize=7, ncol=3, loc="upper center")
    axs[1].set_ylim(0, 1.25)
    axs[2].axhline(0, color="k", lw=0.8)
    axs[2].set_xlabel("Harmônico h")
    axs[2].set_ylabel("f_h / h − fundamental (cents)")
    axs[2].set_title("Harmônicos não são múltiplos exatos")
    for a in axs[1:]:
        a.set_xticks(range(1, 6))
    fig.suptitle("Gravações reais — harmônicos das cordas soltas (bateria afinada)")
    fig.tight_layout()
    fig.savefig(FIG / "g2_harmonicos.png")
    plt.close(fig)


def fig_acerto_ataque(blocos):
    """Figura: acerto de nota em função do tempo desde a batida (erros de oitava no ataque)."""
    b = blocos[(blocos.estado == "nota") & (blocos.bateria.isin(["01", "02", "03"]))].copy()
    b["acerto"] = b.nota == b.nota_ref
    b["faixa"] = (b.t_ataque // 0.2) * 0.2 + 0.1
    b = b[b.t_ataque < 3.0]
    tab = b.groupby(["corda", "faixa"]).acerto.mean().mul(100).reset_index()
    fase = b.assign(fase=np.where(b.t_ataque < 0.8, "até 0,8 s", "depois de 0,8 s")).groupby(["corda", "fase"]).acerto.mean().mul(100)
    salvar(fase.unstack().reindex(ORDEM).reset_index(), "g3_acerto_ataque")
    classe_nota = lambda n: n[:-1]
    b["tipo"] = np.where(b.acerto, "nota certa",
                         np.where(b.nota.map(classe_nota) == b.nota_ref.map(classe_nota), "erro de oitava", "outra nota"))
    tipos = b.groupby("corda").tipo.value_counts(normalize=True).mul(100).unstack(fill_value=0).reindex(ORDEM).reset_index()
    total = b.tipo.value_counts(normalize=True).mul(100)
    tipos = pd.concat([tipos, pd.DataFrame([{"corda": "todas", **total.to_dict()}])], ignore_index=True)
    salvar(tipos, "g3_tipos_de_erro")
    fig, ax = plt.subplots(figsize=(8, 3.8))
    # cordas sempre em 100% ficariam escondidas sob as outras linhas no topo: são desenhadas mais grossas,
    # por baixo, e a legenda diz que ficaram em 100%
    largura = 9
    for c in ORDEM:
        g = tab[tab.corda == c]
        sempre = bool((g.acerto >= 99.95).all())
        if sempre:  # faixas encaixadas: a primeira mais larga, as seguintes mais finas por cima
            ax.plot(g.faixa, g.acerto, "-", color=COR[c], lw=largura, alpha=0.6, zorder=1, solid_capstyle="butt",
                    label=f"{c} (100% sempre)")
            largura -= 4.5
        else:
            ax.plot(g.faixa, g.acerto, "o-", ms=3, color=COR[c], lw=1.5, zorder=3, label=c)
    ax.axvline(0.8, color="k", ls="--", lw=1)
    ax.text(0.83, 15, "0,8 s", fontsize=8)
    ax.set_ylim(0, 103)
    ax.set_xlabel("Tempo após o ataque (s)")
    ax.set_ylabel("Blocos com a nota certa (%)")
    ax.set_title("Gravações reais — os erros de oitava se concentram no ataque das cordas graves")
    ax.legend(fontsize=8, ncol=3, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "g3_acerto_ataque.png")
    plt.close(fig)


def fig_ruido(arqs, blocos, args):
    """Figura: ruído do quarto, limiar de energia e notas falsas com cada clareza mínima."""
    linhas = []
    for caminho, corda, bat in arqs:
        fs, x = ler_audio(caminho)
        primeiro = ataques(x, fs)[0]
        af = Afinador(limiar_db=-200, clareza_min=0, filtro=not args.sem_filtro)
        jan, ini = af.amostras_necessarias(fs), af.amostras_necessarias(fs, completo=False)
        for i in range(ini, int((primeiro - 0.05) * fs), int(fs * 0.016)):
            af.historico = []
            r = af.processar(x[max(0, i - jan):i], fs)
            linhas.append({"arquivo": caminho.name, "rms_db": r["rms_db"], "clareza": r["clareza"]})
    ruido = pd.DataFrame(linhas)
    nota = blocos[(blocos.estado == "nota") & (blocos.t_ataque.between(INICIO_ESTAVEL, FIM_ESTAVEL))]
    res = []
    for cmin in (0.6, 0.75, 0.85, 0.9):
        acima = ruido.rms_db >= -50
        res.append({"clareza_min": cmin, "janelas_de_ruido": len(ruido), "acima_do_limiar_%": 100 * acima.mean(),
                    "notas_falsas": int((acima & (ruido.clareza >= cmin)).sum()),
                    "notas_falsas_%": 100 * (acima & (ruido.clareza >= cmin)).mean(),
                    "blocos_de_nota_perdidos_%": 100 * (nota.clareza < cmin).mean()})
    salvar(pd.DataFrame(res), "g4_ruido_quarto")
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.8))
    axs[0].hist(ruido.rms_db, bins=40, color="#7f7f7f")
    axs[0].axvline(-50, color="k", lw=1.2)
    axs[0].text(-49.5, axs[0].get_ylim()[1] * 0.85, "limiar\n−50 dBFS", fontsize=8)
    axs[0].set_xlabel("Nível do ruído do quarto (dBFS)")
    axs[0].set_ylabel("Janelas")
    axs[0].set_title("O limiar de energia sozinho não barra o ruído")
    bins = np.linspace(0, 1, 41)
    axs[1].hist(ruido.clareza, bins=bins, color="#7f7f7f", alpha=0.8, density=True, label="ruído do quarto")
    axs[1].hist(nota.clareza, bins=bins, color="#2ca02c", alpha=0.6, density=True, label="notas (parte estável)")
    for cmin, est in ((0.6, ":"), (0.85, "--")):
        axs[1].axvline(cmin, color="k", ls=est, lw=1.2)
        axs[1].text(cmin - 0.01, axs[1].get_ylim()[1] * 0.9, f"{cmin}", fontsize=8, ha="right")
    axs[1].set_xlabel("Clareza (pico da autocorrelação normalizada)")
    axs[1].set_ylabel("Densidade")
    axs[1].set_title("A clareza separa ruído de nota")
    axs[1].legend(fontsize=8, loc="upper left")
    fig.suptitle("Gravações reais — silêncio e ruído de ambiente")
    fig.tight_layout()
    fig.savefig(FIG / "g4_ruido_quarto.png")
    plt.close(fig)


def fig_repetibilidade(bat):
    """Figura: dispersão das leituras entre batidas da mesma corda."""
    res = bat.groupby(["bateria", "corda"]).agg(batidas=("batida", "size"), media=("cents_afinador", "mean"),
                                                desvio_padrao=("cents_afinador", "std"),
                                                variacao=("cents_afinador", lambda s: s.max() - s.min())).reset_index()
    res["bateria"] = res.bateria.map(lambda b: BATERIA.get(b, b))
    salvar(res, "g5_repetibilidade")
    piv = res.pivot(index="corda", columns="bateria", values="desvio_padrao").reindex(ORDEM)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    piv.plot.bar(ax=ax, rot=0, width=0.75)
    ax.axhline(2, color="k", ls="--", lw=1)
    ax.text(-0.4, 2.05, "meta da ficha: 2 ¢", fontsize=8)
    ax.set_ylim(0, 2.3)
    ax.set_xlabel("")
    ax.set_ylabel("Desvio-padrão entre batidas (cents)")
    ax.set_title("Gravações reais — repetibilidade (5 batidas por corda)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "g5_repetibilidade.png")
    plt.close(fig)


def fig_decaimento(blocos, bat):
    """Desvio de cada bloco em relação à mediana da parte estável da própria batida, ao longo da nota."""
    b = blocos[(blocos.estado == "nota") & (blocos.nota == blocos.nota_ref) & (blocos.bateria.isin(["01", "02", "03"]))].copy()
    ref = bat.set_index(["arquivo", "batida"]).f0_afinador_hz
    b = b[b.set_index(["arquivo", "batida"]).index.isin(ref.index)]
    b["rel"] = cents(b.f0_estavel.astype(float).values, ref.loc[list(zip(b.arquivo, b.batida))].values)
    b = b[b.t_ataque < 3.0]
    b["faixa"] = (b.t_ataque // 0.2) * 0.2 + 0.1
    tab = b.groupby(["corda", "faixa"]).rel.median().reset_index()
    resumo = b.assign(fase=pd.cut(b.t_ataque, [0, 0.4, 0.8, 2.0, 3.0], labels=["0–0,4 s", "0,4–0,8 s", "0,8–2,0 s", "2,0–3,0 s"]))
    salvar(resumo.groupby(["corda", "fase"], observed=True).rel.median().unstack().reindex(ORDEM).reset_index(), "g7_decaimento")
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.axvspan(INICIO_ESTAVEL, FIM_ESTAVEL, color="#2ca02c", alpha=0.07)
    for c in ORDEM:
        g = tab[tab.corda == c]
        ax.plot(g.faixa, g.rel, "o-", ms=3, color=COR[c], label=c)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("Tempo após o ataque (s)")
    ax.set_ylabel("Desvio rel. à parte estável (cents)")
    ax.set_title("Gravações reais — a nota começa mais aguda e baixa enquanto o som decai")
    ax.legend(fontsize=8, ncol=6, loc="upper right")
    ymin, ymax = ax.get_ylim()
    ax.text(INICIO_ESTAVEL + 0.04, ymin + 0.05 * (ymax - ymin), "parte estável usada nas medidas", fontsize=8, color="#2ca02c")
    fig.tight_layout()
    fig.savefig(FIG / "g7_decaimento.png")
    plt.close(fig)


def fig_meio_semitom(blocos, arqs):
    """Figura: corda muito desafinada (mais de meio semitom) mostrada como a nota vizinha."""
    nomes = [a.name for a, c, b in arqs if b == "04"]
    if not nomes:
        return
    b = blocos[(blocos.arquivo == nomes[0]) & (blocos.estado == "nota")].copy()
    corda = b.corda.iloc[0]
    b["c_corda"] = cents(b.f0_estavel.astype(float), CORDAS[corda])
    t_fim = b.t.max()
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for nota, cor in [(corda, "#ff7f0e"), (None, "#1f77b4")]:
        g = b[b.nota == corda] if nota else b[b.nota != corda]
        rot = f"exibido como {corda}" if nota else f"exibido como {g.nota.mode()[0] if len(g) else '-'}"
        ax.plot(g.t, g.c_corda, "o", ms=3, color=cor, label=rot)
    ax.axhline(-50, color="k", ls="--", lw=1)
    ax.text(0.2, -48, "fronteira entre as notas (−50 ¢)", fontsize=8)
    ax.set_xlim(0, t_fim + 0.3)
    ax.set_xlabel("Tempo (s)")
    ax.set_ylabel(f"Desvio em relação a {corda} (cents)")
    ax.set_title(f"Gravação real — corda {corda} a ~−60 ¢: o afinador mede certo, mas mostra a nota vizinha")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "g6_meio_semitom.png")
    plt.close(fig)


def resumo(bat):
    """Tabela-resumo das gravações por corda."""
    res = bat.groupby(["bateria", "corda"]).agg(afinador=("cents_afinador", "median"), fft1s=("cents_fft1s", "median"),
                                                app=("cents_app", "first"), dif_fft=("dif_afinador_fft", "median"),
                                                acerto_batida=("acerto_batida_%", "mean"), acerto_estavel=("acerto_estavel_%", "mean")).reset_index()
    res["dif_app"] = res.afinador - res.app
    res["bateria"] = res.bateria.map(lambda b: BATERIA.get(b, b))
    salvar(res, "g0_resumo_gravacoes")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gravacoes", default=str(Path(__file__).parent / "gravacoes"))
    p.add_argument("--clareza", type=float, default=0.85)
    p.add_argument("--sem-filtro", action="store_true")
    a = p.parse_args()
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    arqs = ler_gravacoes(a.gravacoes)
    if not arqs:
        raise SystemExit(f"nenhuma gravação violao_NOTA_NN.wav em {a.gravacoes}")
    print(f"{len(arqs)} gravações | clareza mínima {a.clareza} | filtro {'desligado' if a.sem_filtro else 'ligado'}")
    bat, blocos, sinais = analisar_batidas(arqs, ler_referencia(a.gravacoes), a)
    salvar(bat, "g0_batidas")
    resumo(bat)
    fig_medido_referencia(bat)
    fig_harmonicos(bat, sinais)
    fig_acerto_ataque(blocos)
    fig_ruido(arqs, blocos, a)
    fig_repetibilidade(bat)
    fig_meio_semitom(blocos, arqs)
    fig_decaimento(blocos, bat)
    print(f"\n(análise das gravações em {time.time() - t0:.1f} s)")
