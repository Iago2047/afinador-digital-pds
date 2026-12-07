"""Testes complementares com gravações reais: amplitude, distância, microfone, corpo do violão e duas notas.

Arquivos em gravacoes/complementares (Audacity, 48 kHz, mono, 16 bits; celular: Gravador de Voz Fácil, microfone
principal não processado, WAV 48 kHz, sem controle de ganho, redução de ruído nem cancelamento de eco):
  violao_E2_fraca / violao_E2_forte / violao_A2_fraca / violao_A2_forte   amplitude, a 75 cm
  violao_E2_75cm / violao_E2_124cm                                        distância
  celular_E2_75cm                                                         outro microfone, a 75 cm
  corpo_cavalete                                                          batidas no cavalete com as cordas abafadas
  duas_E2A2 / duas_G3B3 / duas_E2E4                                       duas cordas soltas ao mesmo tempo

Diferente das outras análises, aqui o áudio NÃO é normalizado: os níveis são os reais (dBFS), como no tempo real.

Uso: python analise_complementares.py
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.signal import find_peaks

import analise_gravacoes as ag
from pds import Afinador, frequencia_para_nota

PASTA = Path(__file__).parent / "gravacoes" / "complementares"
CONDICOES = [  # arquivo, corda, rótulo, grupo
    ("violao_E2_fraca", "E2", "E2 fraca", "amplitude"),
    ("violao_E2_75cm", "E2", "E2 média", "amplitude"),
    ("violao_E2_forte", "E2", "E2 forte", "amplitude"),
    ("violao_A2_fraca", "A2", "A2 fraca", "amplitude"),
    ("violao_A2_forte", "A2", "A2 forte", "amplitude"),
    ("violao_E2_124cm", "E2", "E2 124 cm", "distância"),
    ("celular_E2_75cm", "E2", "E2 celular", "microfone"),
]
DUAS = [("duas_E2A2", ("E2", "A2"), "E2 + A2 (4ª justa)"), ("duas_G3B3", ("G3", "B3"), "G3 + B3 (3ª maior)"),
        ("duas_E2E4", ("E2", "E4"), "E2 + E4 (2 oitavas)")]


def ler_bruto(caminho):
    """Lê o WAV sem normalizar (amplitude em relação ao fundo de escala, como chega ao afinador)."""
    fs, x = wavfile.read(caminho)
    x = x.astype(float) / 32768
    return fs, x if x.ndim == 1 else x.mean(axis=1)


def batidas_validas(x, fs):
    """Ataques detectados, sem a palma de sincronização e outros ruídos: pico pelo menos 12 dB abaixo do maior."""
    t_at = ag.ataques(x, fs)
    picos = [np.abs(x[int(t * fs):int((t + 0.3) * fs)]).max() for t in t_at]
    return [t for t, p in zip(t_at, picos) if 20 * np.log10(p / max(picos)) > -12]


def oitava_dobrada(f, fref):
    """Desvio em cents de f em relação a fref, descontando oitavas inteiras (erro de oitava não conta como subida)."""
    c = ag.cents(f, fref)
    return c - 1200 * np.round(c / 1200)


def medir_batidas():
    """Métricas por batida: nível, fundamental × 2º harmônico, subida inicial, acerto e oitava no ataque."""
    ag.ler_audio = ler_bruto  # processar_arquivo passa a usar o áudio sem normalizar
    args = argparse.Namespace(clareza=0.85, sem_filtro=False)
    arqs = [(PASTA / f"{a}.wav", c, rot) for a, c, rot, _ in CONDICOES]
    bat, blocos, sinais = ag.analisar_batidas(arqs, {}, args)
    linhas = []
    for (caminho, corda, rot), (_, _, _, grupo) in zip(arqs, CONDICOES):
        fs, x = sinais[caminho.name]
        t_at = ag.ataques(x, fs)
        validas = batidas_validas(x, fs)
        ruido = 20 * np.log10(np.sqrt(np.mean(x[:int(max(0.2, t_at[0] - 0.1) * fs)] ** 2)) + 1e-12)
        for k, t0 in enumerate(t_at):
            if t0 + ag.FIM_ESTAVEL > len(x) / fs or t0 not in validas:
                continue
            i0 = int(t0 * fs)
            f, X = ag.espectro_longo(x[int((t0 + 0.8) * fs):int((t0 + 1.8) * fs)], fs)
            f1, _ = ag.pico(f, X, ag.CORDAS[corda], tol=0.045)
            fa, Xa = ag.espectro_longo(x[i0:i0 + int(0.25 * fs)], fs)
            h1a, h2a = ag.pico(fa, Xa, f1, 0.03)[1], ag.pico(fa, Xa, 2 * f1, 0.03)[1]
            h1e, h2e = ag.pico(f, X, f1, 0.01)[1], ag.pico(f, X, 2 * f1, 0.01)[1]
            b = blocos[(blocos.arquivo == caminho.name) & (blocos.batida == k + 1)]
            notas = b[b.estado == "nota"]
            ataque = notas[notas.t_ataque < 0.8]
            inicio = notas[notas.t_ataque < 0.4]
            oit = corda[:-1] + str(int(corda[-1]) + 1)
            est = b[b.t_ataque.between(0.8, 2.0)]
            linhas.append({
                "condicao": rot, "grupo": grupo, "corda": corda, "batida": k + 1,
                "pico_dbfs": 20 * np.log10(np.abs(x[i0:i0 + int(0.3 * fs)]).max()),
                "nivel_estavel_dbfs": est.rms_db.median(), "ruido_dbfs": ruido,
                "snr_estavel_db": est.rms_db.median() - ruido,
                "fund_menos_2h_ataque_db": 20 * np.log10(h1a / h2a), "fund_menos_2h_estavel_db": 20 * np.log10(h1e / h2e),
                "subida_inicial_cents": np.median(oitava_dobrada(inicio.f0.astype(float), f1)) if len(inicio) else np.nan,
                "acerto_ataque_%": 100 * (ataque.nota == corda).mean() if len(ataque) else np.nan,
                "oitava_ataque_%": 100 * (ataque.nota == oit).mean() if len(ataque) else np.nan,
                "acerto_estavel_%": 100 * (est.nota == corda).mean() if len(est) else np.nan,
                "clareza_estavel": est.clareza.median(),
            })
    df = pd.DataFrame(linhas).merge(
        bat.rename(columns={"bateria": "condicao"})[["condicao", "batida", "dif_afinador_fft"]], on=["condicao", "batida"], how="left")
    return df


def evolucao_fundamental():
    """Fundamental − 2º harmônico em janelas de 0,25 s a cada 0,1 s após o ataque e instante em que a leitura do E2
    fica estável (3 blocos seguidos com E2), para cada força da batida."""
    ag.ler_audio = ler_bruto
    args = argparse.Namespace(clareza=0.85, sem_filtro=False)
    linhas = []
    for arq, rot in [("violao_E2_fraca", "fraca"), ("violao_E2_75cm", "média"), ("violao_E2_forte", "forte")]:
        fs, x, bl = ag.processar_arquivo(PASTA / f"{arq}.wav", args)
        for k, t0 in enumerate(batidas_validas(x, fs)):
            f, X = ag.espectro_longo(x[int((t0 + 0.8) * fs):int((t0 + 1.8) * fs)], fs)
            f1 = ag.pico(f, X, ag.CORDAS["E2"], 0.045)[0]
            n = bl[(bl.t >= t0) & (bl.t < t0 + 2.0) & (bl.estado == "nota")]
            ok, ta = (n.nota == "E2").values, (n.t - t0).values
            t_ok = next((ta[j] for j in range(len(ok) - 2) if ok[j] and ok[j + 1] and ok[j + 2]), np.nan)
            for a in np.arange(0, 1.2, 0.1):
                ff, XX = ag.espectro_longo(x[int((t0 + a) * fs):int((t0 + a + 0.25) * fs)], fs)
                linhas.append({"forca": rot, "batida": k + 1, "t_s": round(a, 1), "leitura_E2_estavel_s": t_ok,
                               "fund_menos_2h_db": 20 * np.log10(ag.pico(ff, XX, f1, 0.03)[1] / ag.pico(ff, XX, 2 * f1, 0.03)[1])})
    d = pd.DataFrame(linhas)
    curva = d.groupby(["forca", "t_s"], sort=False).fund_menos_2h_db.median().unstack()
    res = []
    for forca, c in curva.iterrows():
        v, t = c.values, c.index.values.astype(float)
        i = np.argmax(v >= -10)
        t10 = t[i - 1] + (t[i] - t[i - 1]) * (-10 - v[i - 1]) / (v[i] - v[i - 1]) if i > 0 else t[0]
        res.append({"forca": forca, "t_fund_a_10db_do_2h_s": t10,
                    "leitura_E2_estavel_s": d[d.forca == forca].groupby("batida").leitura_E2_estavel_s.first().median(),
                    **{f"t={tt:.1f}s": vv for tt, vv in zip(t, v)}})
    return pd.DataFrame(res)


def corpo():
    """Espectro médio das batidas no cavalete (cordas abafadas) e decaimento de cada pico."""
    fs, x = ler_bruto(PASTA / "corpo_cavalete.wav")
    t_at = ag.ataques(x, fs)[:5]
    L = int(0.6 * fs)
    S = 0
    for t0 in t_at:
        i0 = int((t0 - 0.02) * fs)
        f, X = ag.espectro_longo(x[i0:i0 + L], fs)
        S = S + X ** 2
    db = 10 * np.log10(S / S.max())
    m = (f > 50) & (f < 450)
    pk, _ = find_peaks(db[m], prominence=3)
    picos = pd.DataFrame({"freq_hz": f[m][pk], "nivel_db": db[m][pk]})
    picos = picos[picos.nivel_db > -20].sort_values("freq_hz")
    queda = []
    for fr in picos.freq_hz:
        v = []
        for t0 in t_at:
            r = []
            for a, b in [(0.0, 0.15), (0.8, 1.2)]:
                i0 = int((t0 - 0.01 + a) * fs)
                seg = x[i0:i0 + int((b - a) * fs)]
                ff, XX = ag.espectro_longo(seg, fs, zp=32)
                s = (ff > fr - 4) & (ff < fr + 4)
                r.append(20 * np.log10(XX[s].max() / np.sqrt(len(seg)) + 1e-12))
            v.append(r[0] - r[1])
        queda.append(np.median(v))
    picos["queda_em_1s_db"] = queda
    return f[m], db[m], picos


def duas_notas():
    """O que o afinador mostra com duas cordas soltas soando juntas (ataque e parte estável)."""
    linhas = []
    for arq, cordas, rot in DUAS:
        fs, x = ler_bruto(PASTA / f"{arq}.wav")
        af = Afinador(clareza_min=0.85)
        hop = int(round(fs * 0.064))
        jan, ini = af.amostras_necessarias(fs), af.amostras_necessarias(fs, completo=False)
        t_at = batidas_validas(x, fs)
        for i in range(ini, len(x) + 1, hop):
            t = i / fs
            ant = [a for a in t_at if a <= t]
            if not ant:
                continue
            ta = t - ant[-1]
            r = af.processar(x[max(0, i - jan):i], fs)
            if ta > 2.0:
                continue
            linhas.append({"par": rot, "trecho": "ataque (0–0,8 s)" if ta < 0.8 else "estável (0,8–2,0 s)",
                           "estado": r["estado"], "nota": r.get("nota") if r["estado"] == "nota" else None,
                           "cents": r.get("cents") if r["estado"] == "nota" else np.nan})
    d = pd.DataFrame(linhas)
    res = []
    for (par, trecho), g in d.groupby(["par", "trecho"], sort=False):
        cordas = [c for a, c, r in DUAS if r == par][0]
        n = len(g)
        notas = g[g.estado == "nota"]
        cont = notas.nota.value_counts()
        res.append({"par": par, "trecho": trecho, "blocos": n,
                    "sem_nota_%": 100 * (g.estado != "nota").mean(),
                    f"nota_grave_%": 100 * (notas.nota == cordas[0]).sum() / n,
                    f"nota_aguda_%": 100 * (notas.nota == cordas[1]).sum() / n,
                    "outra_%": 100 * (~notas.nota.isin(cordas)).sum() / n,
                    "mais_exibidas": ", ".join(f"{k} {100 * v / n:.0f}%" for k, v in cont.head(3).items())})
    return pd.DataFrame(res)


def figura(df, fc, dbc, picos, duas):
    ordem = [r for _, _, r, _ in CONDICOES]
    cor = {"amplitude": "#3182bd", "distância": "#e6550d", "microfone": "#31a354"}
    fig, axs = plt.subplots(2, 2, figsize=(11.5, 7.6))
    res = df.groupby("condicao").agg(pico=("pico_dbfs", "median"), f2a=("fund_menos_2h_ataque_db", "median"),
                                     f2e=("fund_menos_2h_estavel_db", "median"), sub=("subida_inicial_cents", "median"),
                                     oit=("oitava_ataque_%", "mean"), grupo=("grupo", "first")).reindex(ordem)
    x0 = np.arange(len(ordem))

    ax = axs[0, 0]
    ax.bar(x0 - 0.2, res.f2a, 0.4, color=[cor[g] for g in res.grupo], label="ataque (0–0,25 s)")
    ax.bar(x0 + 0.2, res.f2e, 0.4, color=[cor[g] for g in res.grupo], alpha=0.45, label="parte estável")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x0)
    ax.set_xticklabels(ordem, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Fundamental − 2º harmônico (dB)")
    ax.set_title("Fundamental em relação ao 2º harmônico")
    ax.legend(fontsize=7)

    ax = axs[0, 1]
    ax.bar(x0, res.oit, color=[cor[g] for g in res.grupo])
    for i, (p, o) in enumerate(zip(res.pico, res.oit)):
        ax.text(i, o + 1.5, f"pico\n{p:.0f} dBFS", ha="center", fontsize=6.5)
    ax.set_xticks(x0)
    ax.set_xticklabels(ordem, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Blocos com erro de oitava no ataque (%)")
    ax.set_ylim(0, max(res.oit.max() * 1.35, 10))
    ax.set_title("Erro de oitava (barras) e subida inicial da nota (◆)")
    ax2 = ax.twinx()
    ax2.plot(x0, res["sub"], "D", color="k", ms=6)
    ax2.set_ylabel("Subida nos primeiros 0,4 s (cents)")
    ax2.set_ylim(0, max(res["sub"].max() * 1.35, 10))

    ax = axs[1, 0]
    ax.plot(fc, dbc, color="#555", lw=1)
    for _, p in picos.iterrows():
        ax.annotate(f"{p.freq_hz:.0f}", (p.freq_hz, p.nivel_db), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=7)
    for c, fr in ag.CORDAS.items():
        ax.axvline(fr, color=ag.COR[c], ls="--", lw=1)
        ax.text(fr, -38, c, color=ag.COR[c], fontsize=8, ha="center")
    ax.set_xlim(50, 360)
    ax.set_ylim(-40, 3)
    ax.set_xlabel("Frequência (Hz)")
    ax.set_ylabel("Nível relativo (dB)")
    ax.set_title("Corpo do violão: batidas no cavalete, cordas abafadas")

    ax = axs[1, 1]
    est = duas[duas.trecho.str.startswith("estável")].set_index("par")
    ata = duas[duas.trecho.str.startswith("ataque")].set_index("par")
    pares = list(est.index)
    xx = np.arange(len(pares))
    for j, (tab, rot, desl) in enumerate([(ata, "ataque", -0.2), (est, "estável", 0.2)]):
        base = np.zeros(len(pares))
        for col, nome, c in [("nota_grave_%", "nota grave", "#3182bd"), ("nota_aguda_%", "nota aguda", "#fd8d3c"),
                             ("outra_%", "outra nota", "#d62728"), ("sem_nota_%", "sem nota", "#bbbbbb")]:
            v = tab.loc[pares, col].values
            ax.bar(xx + desl, v, 0.38, bottom=base, color=c, label=nome if j == 0 else None, edgecolor="white")
            base += v
        for i in range(len(pares)):
            ax.text(xx[i] + desl, 101, rot, ha="center", fontsize=7)
    ax.set_xticks(xx)
    ax.set_xticklabels(pares, fontsize=8)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Blocos (%)")
    ax.set_title("Duas cordas juntas (violão real)")
    ax.legend(fontsize=7, loc="lower right")
    fig.suptitle("Testes complementares com o violão: amplitude (azul), distância (laranja) e microfone (verde)")
    fig.tight_layout()
    fig.savefig(ag.FIG / "x_complementares.png")
    plt.close(fig)


def main():
    df = medir_batidas()
    ag.salvar(df, "x1_batidas_complementares")
    res = df.groupby("condicao", sort=False)[["pico_dbfs", "nivel_estavel_dbfs", "ruido_dbfs", "snr_estavel_db",
                                              "fund_menos_2h_ataque_db", "fund_menos_2h_estavel_db", "subida_inicial_cents",
                                              "acerto_ataque_%", "oitava_ataque_%", "acerto_estavel_%", "clareza_estavel",
                                              "dif_afinador_fft"]].median()
    res["batidas"] = df.groupby("condicao", sort=False).size()
    ag.salvar(res.reset_index(), "x1_resumo_condicoes")
    ag.salvar(evolucao_fundamental(), "x4_evolucao_fundamental")
    fc, dbc, picos = corpo()
    ag.salvar(picos, "x2_ressonancias_corpo")
    duas = duas_notas()
    ag.salvar(duas, "x3_duas_notas_reais")
    figura(df, fc, dbc, picos, duas)


if __name__ == "__main__":
    main()
