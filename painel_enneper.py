"""Parametrização e visualização da superfície de Enneper em notebooks."""

import sys

import ipywidgets as widgets
import numpy as np
import plotly.graph_objects as go

AZUL = "#167483"
ESCURO = "#15354b"
LARANJA = "#bd481d"
ROXO = "#71398e"
CINZA = "#5c6c75"
BORDA = "#dbe4e9"
BRANCO = "#ffffff"
ESTILO_SLIDER = {"description_width": "initial", "handle_color": "#0057B8"}
CAMERA = dict(eye=dict(x=1.48, y=1.64, z=1.05), projection=dict(type="orthographic"))
RAIO_INICIAL = 0.8
RESOLUCAO_INICIAL = 22


def parametrizacao(u, v):
    return u - u**3/3 + u*v**2, v - v**3/3 + u**2*v, u**2 - v**2


def enneper(u, v):
    u, v = np.broadcast_arrays(u, v)
    return np.stack(parametrizacao(u, v))


def area_bordo(r):
    return np.pi*(r**2 + r**4 + r**6/3), 2*np.pi*r*(1 + r**2)


def dados_ponto(u, v):
    w = 1 + u*u + v*v
    xu = np.array([1-u*u+v*v, 2*u*v, 2*u])
    xv = np.array([2*u*v, 1+u*u-v*v, -2*v])
    normal = np.array([-2*u, 2*v, 1-u*u-v*v])/w
    k1 = 2/w**2
    return enneper(u, v), xu, xv, normal, (-k1*k1, 0, k1, -k1)

def polar(rho, theta):
    return rho * np.cos(theta), rho * np.sin(theta)

def malha_disco(r, aneis, setores):
    angulos = np.linspace(0, 2*np.pi, setores, endpoint=False)
    raios = np.linspace(0, r, aneis + 1)[1:, None]
    u_anel, v_anel = polar(raios, angulos)
    uv = np.stack([np.r_[0, u_anel.ravel()], np.r_[0, v_anel.ravel()]])

    indices = np.arange(1, 1 + aneis*setores).reshape(aneis, setores)
    proximos = np.roll(indices, -1, axis=1)
    leque = np.column_stack([np.zeros(setores, dtype=int), indices[0], proximos[0]])
    interno, externo = indices[:-1].ravel(), indices[1:].ravel()
    interno_seg, externo_seg = proximos[:-1].ravel(), proximos[1:].ravel()
    faces = np.vstack([
        leque,
        np.column_stack([interno, externo, externo_seg]),
        np.column_stack([interno, externo_seg, interno_seg]),
    ])
    return uv, faces

def circunferencia(r, amostras=361):
    return np.stack(polar(r, np.linspace(0, 2*np.pi, amostras)))

def estilo_3d():
    eixo = dict(backgroundcolor="#f3f7f9", gridcolor="#d9e4e9", zerolinecolor="#b9cbd3", nticks=5)
    return dict(
        template="plotly_white", height=520, font=dict(color=ESCURO, size=13),
        margin=dict(l=0, r=0, b=0, t=34), uirevision="enneper",
        scene=dict(
            aspectmode="data", camera=CAMERA,
            uirevision="mesma-camera",
            xaxis={"title": "x", **eixo}, yaxis={"title": "y", **eixo}, zaxis={"title": "z", **eixo},
        ),
        legend=dict(orientation="h", x=0.02, y=0.01, bgcolor="rgba(255,255,255,0.9)"),
    )

def traco_superficie():
    return go.Mesh3d(
        name="Superfície", color=AZUL, opacity=0.94, showlegend=False,
        lighting=dict(ambient=0.80, diffuse=0.65, specular=0.10, roughness=0.75),
        hovertemplate="u=%{customdata[0]:.3f}, v=%{customdata[1]:.3f}<br>"
                      "x=%{x:.3f}, y=%{y:.3f}, z=%{z:.3f}<extra></extra>",
    )

def carregar_malha(traco, uv, faces, xyz):
    traco.x, traco.y, traco.z = xyz
    traco.i, traco.j, traco.k = faces.T
    traco.customdata = uv.T

def linha_3d(nome, cor, largura=4, **estilo):
    return go.Scatter3d(
        name=nome, mode="lines", line=dict(color=cor, width=largura, **estilo),
        hoverinfo="skip", showlegend=False,
    )

def curva_parametrica(r, amostras=361):
    return enneper(*circunferencia(r, amostras))

def figura_base(r=0.8, resolucao=22, so_bordo=False):
    traco = traco_superficie()
    uv, faces = malha_disco(r, resolucao, 4*resolucao)
    if not so_bordo:
        carregar_malha(traco, uv, faces, enneper(*uv))
    bordo = linha_3d("Bordo", ESCURO, 6)
    bordo.x, bordo.y, bordo.z = curva_parametrica(r)
    figura = go.Figure([bordo] if so_bordo else [traco, bordo])
    figura.update_layout(**estilo_3d(), title=f"{'Bordo' if so_bordo else 'Superfície'} · r = {r:.2f}")
    return figura

RAIO_CRITICO = float(np.sqrt(3))
RAIOS_EXEMPLO = [("0,5", 0.5), ("0,8", 0.8), ("1", 1.0), ("1,5", 1.5),
                 ("√3", RAIO_CRITICO), ("2", 2.0)]
MODOS = [
    ("Superfície uniforme", "uniforme"), ("Altura z", "z"),
    ("Curvatura gaussiana K", "K"), ("Curvatura média H", "H"),
    ("Curvatura principal k₁", "k1"), ("Curvatura principal k₂", "k2"),
    ("Malha paramétrica", "malha"), ("Curva de bordo", "bordo"),
]

ROTULOS_MODO = {modo: rotulo for rotulo, modo in MODOS}


def estado_raio(r):
    if np.isclose(r, 1, rtol=0, atol=1e-12):
        estabilidade = "Crítica · segunda variação degenerada"
    elif r < 1:
        estabilidade = "Estritamente estável"
    else:
        estabilidade = "Instável"
    if np.isclose(r, RAIO_CRITICO, rtol=0, atol=1e-12):
        intersecoes = "Início · dois pontos duplos no bordo"
    elif r < RAIO_CRITICO:
        intersecoes = "Ausentes"
    else:
        intersecoes = "Presentes"
    return estabilidade, intersecoes

def preimagens_duplas(b):
    a = np.sqrt(3*(1+b*b))
    return ((a, b), (-a, b)), ((b, a), (b, -a))

def curvas_duplas(r):
    if r < RAIO_CRITICO:
        return [np.zeros((3, 0)), np.zeros((3, 0))]
    b = np.linspace(-np.sqrt(max(0, r*r-3)/4), np.sqrt(max(0, r*r-3)/4), 101)
    return [enneper(*par[0]) for par in preimagens_duplas(b)]

def linhas_parametricas(r):
    """Amostra meridianos e anéis independentemente da resolução das faces."""
    curvas = [curva_parametrica(rho, 145) for rho in np.linspace(r/7, r, 7)]
    raios = np.linspace(0, r, 41)
    angulos = np.linspace(0, 2*np.pi, 16, endpoint=False)
    curvas.extend(enneper(*polar(raios, theta)) for theta in angulos)
    separador = np.full((3, 1), np.nan)
    return np.concatenate([np.hstack([curva, separador]) for curva in curvas], axis=1)

def traco_vetor(nome, cor):
    traco = linha_3d(nome, cor, 6)
    traco.showlegend = True
    return traco

def painel_dominio(tipo=go.FigureWidget):
    disco = go.Scatter(fill="toself", fillcolor="#e0f1f2", name="Disco",
                      mode="lines", line=dict(color=AZUL, width=2),
                      hoverinfo="skip", showlegend=False)
    ponto = go.Scatter(mode="markers", marker=dict(color=LARANJA, size=10),
                       name="Parâmetro selecionado", showlegend=False,
                       hovertemplate="u=%{x:.3f}, v=%{y:.3f}<extra></extra>")
    figura = tipo([disco, ponto])
    figura.update_layout(
        title=dict(text="Disco dos parâmetros", x=0.04, font=dict(size=15)),
        width=295, height=265, margin=dict(l=43, r=12, t=30, b=34), template="plotly_white",
        font=dict(color=ESCURO), xaxis=dict(title="u", fixedrange=True, constrain="domain"),
        yaxis=dict(title="v", fixedrange=True, scaleanchor="x", scaleratio=1, constrain="domain"),
    )
    return figura

def figura_dashboard(tipo=go.FigureWidget):
    ponto = go.Scatter3d(
        name="Ponto selecionado", mode="markers",
        marker=dict(color=LARANJA, size=6, line=dict(color=BRANCO, width=1)),
        hovertemplate="Ponto selecionado<br>x=%{x:.3f}, y=%{y:.3f}, z=%{z:.3f}<extra></extra>",
        showlegend=False,
    )
    plano = go.Mesh3d(i=[0, 0], j=[1, 2], k=[2, 3], color="#f7a166",
                     opacity=0.37, hoverinfo="skip", showlegend=False, name="Plano tangente")
    cruzamentos = [
        go.Scatter3d(name="Autointerseção", mode="lines+markers",
                     line=dict(color=ROXO, width=7), marker=dict(color=ROXO, size=3),
                     showlegend=False, hovertemplate="Autointerseção<extra></extra>")
        for _ in range(2)
    ]
    extremos = go.Scatter3d(
        x=[0, 0], y=[0, 0], z=[3, -3], name="Primeiros pontos duplos",
        mode="markers", marker=dict(color=ROXO, size=6, symbol="diamond"),
        hovertemplate="Ponto duplo (0, 0, %{z:.0f})<extra></extra>", showlegend=False,
    )
    secoes = [linha_3d("Seção " + nome, cor, 5, dash="dash")
              for nome, cor in [("k₁", AZUL), ("k₂", ROXO)]]
    figura = tipo([
        traco_superficie(), linha_3d("Bordo", ESCURO, 6), linha_3d("Malha", CINZA, 2),
        *cruzamentos, extremos, plano, *secoes,
        traco_vetor("Xᵤ", AZUL), traco_vetor("Xᵥ", ROXO), traco_vetor("N", LARANJA), ponto,
    ])
    figura.update_layout(**estilo_3d())
    return figura

ESCALAS = {
    "z": ("Altura z", "RdBu"),
    "K": ("K", "Viridis"),
    "k1": ("k₁", "Cividis"),
    "k2": ("k₂", "Magma"),
}


def colorir(traco, modo, uv, z, r):
    traco.showscale = modo in ESCALAS
    if modo not in ESCALAS:
        traco.intensity = None
        traco.color = "#718190" if modo == "H" else AZUL
        return

    if modo == "z":
        valores, limites = z, (-r*r, r*r)
    else:
        k1 = 2/(1 + np.sum(uv**2, axis=0))**2
        k1_bordo = 2/(1+r*r)**2
        if modo == "K":
            valores, limites = -k1**2, (-4, -k1_bordo**2)
        elif modo == "k1":
            valores, limites = k1, (k1_bordo, 2)
        else:
            valores, limites = -k1, (-2, -k1_bordo)
    titulo, escala = ESCALAS[modo]
    traco.intensity = np.asarray(valores).tolist()
    traco.colorscale, traco.cmin, traco.cmax = escala, *limites
    traco.colorbar = dict(title=titulo, thickness=13, len=0.62, x=0.97)


CONTROLES = {
    "raio": ("Raio r", 0.1, 3, 0.01, RAIO_INICIAL, 3, 245),
    "resolucao": ("Anéis", 8, 42, 1, RESOLUCAO_INICIAL, 0, 225),
    "opacidade": ("Opacidade", 0.15, 1, 0.01, 0.94, 2, 225),
    "fracao": ("ρ/r", 0, 1, 0.01, 0.56, 2, 245),
    "angulo": ("θ (°)", 0, 359, 1, 35, 0, 245),
}
CAMADAS = (
    ("bordo", "Bordo", True), ("malha", "Malha", False),
    ("tangentes", "Tangentes", False), ("normal", "Normal", False),
    ("plano", "Plano tangente", False), ("secoes", "Seções principais", False),
    ("duplas", "Autointerseções", True),
)


def controle_slider(nome):
    rotulo, minimo, maximo, passo, inicial, casas, largura = CONTROLES[nome]
    tipo = widgets.FloatSlider if casas else widgets.IntSlider
    return tipo(
        value=inicial, min=minimo, max=maximo, step=passo, description=rotulo,
        readout_format=f".{casas}f" if casas else "d",
        continuous_update=True, style=ESTILO_SLIDER,
        layout=widgets.Layout(width=f"{largura}px"),
    )


def seletor_modo():
    return widgets.Dropdown(
        options=MODOS, description="Visualização", style={"description_width": "initial"},
        layout=widgets.Layout(width="320px"),
    )


def preencher_malha(superficie, uv, modo, r):
    xyz = enneper(*uv)
    # Listas evitam a reconciliação ambígua de arrays pelo FigureWidget.
    superficie.x, superficie.y, superficie.z = xyz.tolist()
    superficie.customdata = uv.T.tolist()
    colorir(superficie, modo, uv, xyz[2], r)


def preencher_disco(bordo, dominio, disco, r):
    bordo.x, bordo.y, bordo.z = enneper(*disco).tolist()
    dominio.data[0].x, dominio.data[0].y = disco.tolist()
    limite = 1.12*r
    dominio.layout.xaxis.range = dominio.layout.yaxis.range = [-limite, limite]


def preencher_camadas(figura, r, modo, ativo):
    (superficie, bordo, grade, dupla_a, dupla_b, extremos, plano, secao_u, secao_v,
     seta_u, seta_v, seta_n, ponto) = figura.data
    isolado = modo == "bordo"
    mostrar_grade = not isolado and (ativo["malha"] or modo == "malha")
    mostrar_extremos = not isolado and ativo["duplas"] and r >= RAIO_CRITICO
    mostrar_duplas = mostrar_extremos and r > RAIO_CRITICO
    superficie.visible = modo not in ("bordo", "malha")
    bordo.visible = isolado or ativo["bordo"]
    grade.visible = mostrar_grade
    if mostrar_grade:
        xyz = linhas_parametricas(r)
        grade.x, grade.y, grade.z = np.where(np.isnan(xyz), None, xyz).tolist()
    extremos.visible = mostrar_extremos
    dupla_a.visible = dupla_b.visible = mostrar_duplas
    if mostrar_duplas:
        for traco, xyz in zip((dupla_a, dupla_b), curvas_duplas(r)):
            traco.x, traco.y, traco.z = xyz.tolist()
    ponto.visible = not isolado
    plano.visible = not isolado and ativo["plano"]
    seta_u.visible = seta_v.visible = not isolado and ativo["tangentes"]
    seta_n.visible = not isolado and ativo["normal"]
    secao_u.visible = secao_v.visible = not isolado and ativo["secoes"]


def preencher_ponto(figura, dominio, r, fracao, angulo, modo, ativo):
    plano, secao_u, secao_v, seta_u, seta_v, seta_n, ponto = figura.data[6:]
    u, v = polar(fracao*r, np.deg2rad(angulo))
    p, a, b, n, (kg, hm, ka, kb) = dados_ponto(u, v)
    tang_u, tang_v = a/np.linalg.norm(a), b/np.linalg.norm(b)
    escala = 0.24*r*np.sqrt(1+r*r)
    mostrar_ponto = modo != "bordo"
    ponto.x, ponto.y, ponto.z = p[:, None].tolist()
    dominio.data[1].x, dominio.data[1].y = [u], [v]
    if mostrar_ponto and ativo["plano"]:
        cantos = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
        xyz = np.column_stack([p + 0.65*escala*(s*tang_u + t*tang_v) for s, t in cantos])
        plano.x, plano.y, plano.z = xyz.tolist()
    vetores = [
        (seta_u, tang_u, n, "tangentes"), (seta_v, tang_v, n, "tangentes"),
        (seta_n, n, tang_u, "normal"),
    ]
    for seta, versor, transversal, chave in vetores:
        if mostrar_ponto and ativo[chave]:
            ponta = p + escala*versor
            base = ponta - 0.24*escala*versor
            asa = 0.11*escala*transversal
            xyz = np.column_stack([p, ponta, base + asa, ponta, base - asa])
            seta.x, seta.y, seta.z = xyz.tolist()
    if mostrar_ponto and ativo["secoes"]:
        limite = min(0.35, 0.75*escala)
        passo = np.linspace(-limite, limite, 31)
        for secao, tangente, k in [(secao_u, tang_u, ka), (secao_v, tang_v, kb)]:
            xyz = p[:, None] + tangente[:, None]*passo + n[:, None]*(k*passo**2/2)
            secao.x, secao.y, secao.z = xyz.tolist()

    def vetor(valores):
        return "(" + ", ".join(f"{q:.4f}" for q in valores) + ")"

    return (
        f'<div style="border-top:1px solid {BORDA}; padding:10px 4px; color:{ESCURO}">'
        f'<b>Ponto hiperbólico</b><br>(u, v) = {vetor((u, v))}<br>'
        f'X = {vetor(p)}<br>Xᵤ = {vetor(a)}<br>Xᵥ = {vetor(b)}<br>N = {vetor(n)}<br>'
        f'K = {kg:.5g} · H = {hm:g}<br>k₁ = {ka:.5g} · k₂ = {kb:.5g}</div>'
    )


def titulo_modo(modo):
    return dict(
        text="H = 0 em todo o disco" if modo == "H" else ROTULOS_MODO[modo],
        x=0.035, font=dict(size=17),
    )


def texto_indicadores(r):
    area, comprimento = area_bordo(r)
    estabilidade, intersecoes = estado_raio(r)
    return (
        f'<div style="padding:10px 12px; border-top:1px solid {BORDA}; '
        f'border-bottom:1px solid {BORDA}; color:{ESCURO}; line-height:1.7">'
        f'<b>r = {r:.5g}</b> &nbsp; H = 0 &nbsp; A = {area:.4f} unid.² '
        f'&nbsp; L = {comprimento:.4f} unid.<br>'
        f'<b>Estabilidade</b> {estabilidade} &nbsp; <b>Autointerseções</b> {intersecoes}</div>'
    )

def painel_colab():
    """Exibe os controles e as duas figuras na mesma saída HTML do Colab."""
    from json import dumps, loads
    from uuid import uuid4

    from google.colab import output
    from IPython.display import HTML, JSON
    from plotly.offline import get_plotlyjs_version

    def quadro(valores, revisao):
        numeros = {}
        for nome, (_, minimo, maximo, _, _, casas, _) in CONTROLES.items():
            valor = float(valores[nome]) if casas else int(valores[nome])
            if not minimo <= valor <= maximo:
                raise ValueError(f"Valor inválido para {nome}.")
            numeros[nome] = valor
        modo = valores["modo"]
        if modo not in ROTULOS_MODO:
            raise ValueError("Modo de visualização inválido.")
        ativo = {nome: bool(valores[nome]) for nome, _, _ in CAMADAS}

        r, resolucao = numeros["raio"], numeros["resolucao"]
        figura, dominio = figura_dashboard(go.Figure), painel_dominio(go.Figure)
        superficie, bordo = figura.data[:2]
        superficie.opacity = numeros["opacidade"]
        uv, faces = malha_disco(r, resolucao, 4*resolucao)
        superficie.i, superficie.j, superficie.k = faces.T.tolist()
        preencher_malha(superficie, uv, modo, r)
        preencher_disco(bordo, dominio, circunferencia(r), r)
        preencher_camadas(figura, r, modo, ativo)
        ficha = preencher_ponto(figura, dominio, r, numeros["fracao"], numeros["angulo"], modo, ativo)
        figura.layout.title = titulo_modo(modo)
        figura.layout.scene.uirevision = f"camera-colab-{int(revisao)}"
        dominio.layout.width = None
        return {
            "superficie": loads(figura.to_json()), "dominio": loads(dominio.to_json()),
            "indicadores": texto_indicadores(r), "ficha": ficha,
        }

    def atualizar(valores, revisao):
        return JSON(quadro(valores, revisao))

    identificador = f"enneper-{uuid4().hex}"
    callback = f"enneper.{identificador}"
    output.register_callback(callback, atualizar)

    def slider(nome):
        rotulo, minimo, maximo, passo, inicial, casas, _ = CONTROLES[nome]
        return (
            f'<label>{rotulo} <input name="{nome}" type="range" min="{minimo}" max="{maximo}" '
            f'step="{passo}" value="{inicial}" data-casas="{casas}"> '
            f'<output>{inicial:.{casas}f}</output></label>'
        )

    opcoes = "".join(f'<option value="{modo}">{rotulo}</option>' for rotulo, modo in MODOS)
    atalhos = "".join(f'<button type="button" data-raio="{r}">{rotulo}</button>' for rotulo, r in RAIOS_EXEMPLO)
    caixas = "".join(
        f'<label><input name="{nome}" type="checkbox"{" checked" if inicial else ""}> {rotulo}</label>'
        for nome, rotulo, inicial in CAMADAS
    )
    iniciais = {nome: dados[4] for nome, dados in CONTROLES.items()}
    iniciais.update({nome: inicial for nome, _, inicial in CAMADAS}, modo="uniforme")
    primeiro = quadro(iniciais, 0)
    estados_iniciais = dumps(primeiro).replace("<", r"\u003c")

    return HTML(f"""
<style>
.enneper-colab {{ background:white; color:#15354b; font:14px system-ui; padding:6px; }}
.enneper-colab form {{ margin:0; }}
.enneper-colab .linha {{ display:flex; align-items:center; gap:6px 14px; flex-wrap:wrap; padding:4px 0; }}
.enneper-colab label {{ display:inline-flex; align-items:center; gap:5px; }}
.enneper-colab input {{ accent-color:#0057b8; }}
.enneper-colab input[type=range] {{ width:116px; }}
.enneper-colab output {{ width:3.3em; text-align:right; }}
.enneper-colab select, .enneper-colab button {{
    background:#edf2f5; color:#15354b; border:1px solid #d4dfe6; padding:4px 7px;
}}
.enneper-colab button {{ cursor:pointer; }}
.enneper-colab .colunas {{ display:flex; gap:0 12px; flex-wrap:wrap; }}
.enneper-colab .superficie {{ flex:2 1 465px; min-width:0; }}
.enneper-colab .lado {{ flex:1 1 285px; min-width:0; }}
.enneper-colab .ficha {{ line-height:1.65; }}
.enneper-colab .mensagem:empty {{ display:none; }}
</style>
<div id="{identificador}" class="enneper-colab">
  <form>
    <div class="linha">
      {slider("raio")}{slider("resolucao")}
      <label>Visualização <select name="modo">{opcoes}</select></label>{slider("opacidade")}
    </div>
    <div class="linha"><b>Raio de referência</b> {atalhos}
      <button type="button" data-reset>Restaurar padrões</button></div>
    <div class="indicadores">{primeiro["indicadores"]}</div>
    <div class="linha"><b>Ponto no disco</b> {slider("fracao")}{slider("angulo")}</div>
    <div class="linha">{caixas}</div>
  </form>
  <div class="mensagem" role="status">Carregando as figuras…</div>
  <div class="colunas">
    <div class="superficie"></div>
    <div class="lado"><div class="dominio"></div><div class="ficha">{primeiro["ficha"]}</div></div>
  </div>
</div>
<script src="https://cdn.plot.ly/plotly-{get_plotlyjs_version()}.min.js"></script>
<script>
(() => {{
    const raiz = document.getElementById('{identificador}');
    const form = raiz.querySelector('form');
    const raio = form.elements.raio;
    const controles = [...form.querySelectorAll('input, select')];
    const graficos = ['superficie', 'dominio'];
    const mensagem = raiz.querySelector('.mensagem');
    const dadosIniciais = {estados_iniciais};
    let raioSelecionado = raio.valueAsNumber;
    let revisao = 0;
    let pendente = false;
    let atualizando = false;

    const ler = controle => controle.type === 'checkbox' ? controle.checked
        : controle.type === 'range' ? controle.valueAsNumber : controle.value;
    const mostrarLeituras = () => {{
        for (const controle of form.querySelectorAll('input[type=range]')) {{
            const valor = controle === raio ? raioSelecionado : controle.valueAsNumber;
            controle.parentElement.querySelector('output').value = valor.toFixed(Number(controle.dataset.casas));
        }}
    }};

    async function desenhar(dados, metodo) {{
        await Promise.all(graficos.map(nome => Plotly[metodo](
            raiz.querySelector('.' + nome), dados[nome].data, dados[nome].layout, {{responsive: true}}
        )));
        for (const nome of ['indicadores', 'ficha']) {{
            raiz.querySelector('.' + nome).innerHTML = dados[nome];
        }}
    }}

    async function atualizar() {{
        pendente = true;
        if (atualizando) return;
        atualizando = true;
        try {{
            while (pendente) {{
                pendente = false;
                const valores = Object.fromEntries(controles.map(c => [c.name, ler(c)]));
                valores.raio = raioSelecionado;
                const resposta = await google.colab.kernel.invokeFunction('{callback}', [valores, revisao], {{}});
                await desenhar(resposta.data['application/json'], 'react');
            }}
            mensagem.textContent = '';
        }} catch (erro) {{
            mensagem.textContent = 'Execute a célula novamente para atualizar o painel.';
            console.error(erro);
        }} finally {{
            atualizando = false;
        }}
    }}

    desenhar(dadosIniciais, 'newPlot').then(() => {{
        mensagem.textContent = '';
        form.addEventListener('input', evento => {{
            if (evento.target.type !== 'range') return;
            if (evento.target === raio) raioSelecionado = raio.valueAsNumber;
            mostrarLeituras();
            atualizar();
        }});
        form.addEventListener('change', evento => {{
            if (evento.target.type !== 'range') atualizar();
        }});
        for (const botao of form.querySelectorAll('[data-raio]')) {{
            botao.addEventListener('click', () => {{
                raioSelecionado = Number(botao.dataset.raio);
                raio.value = raioSelecionado;
                mostrarLeituras();
                atualizar();
            }});
        }}
        form.querySelector('[data-reset]').addEventListener('click', () => {{
            form.reset();
            raioSelecionado = raio.valueAsNumber;
            revisao++;
            mostrarLeituras();
            atualizar();
        }});
    }}).catch(erro => {{
        mensagem.textContent = 'Não foi possível carregar as figuras. Execute a célula novamente.';
        console.error(erro);
    }});
}})();
</script>
""")


def painel_enneper():
    """Cria o painel com controle de raio, modos de cor e informações do ponto."""
    if "google.colab" in sys.modules:
        return painel_colab()

    raio, modo = controle_slider("raio"), seletor_modo()
    resolucao = controle_slider("resolucao")
    opacidade = controle_slider("opacidade")
    fracao = controle_slider("fracao")
    angulo = controle_slider("angulo")
    opcoes = {
        chave: widgets.Checkbox(
            value=inicial, description=rotulo, indent=False,
            layout=widgets.Layout(width="auto", margin="0 15px 0 0"),
        )
        for chave, rotulo, inicial in CAMADAS
    }

    figura, dominio = figura_dashboard(), painel_dominio()
    superficie, bordo = figura.data[:2]
    indicadores, ficha = widgets.HTML(), widgets.HTML()
    ajustando = False
    revisao = 0
    uv_unitario = None
    circulo_unitario = circunferencia(1)

    def camadas_ativas():
        return {chave: controle.value for chave, controle in opcoes.items()}

    def atualizar_cores(uv, z):
        colorir(superficie, modo.value, uv, z, raio.value)

    def atualizar_malha():
        preencher_malha(superficie, raio.value*uv_unitario, modo.value, raio.value)

    def atualizar_ponto(_=None):
        if ajustando:
            return
        with figura.batch_update(), dominio.batch_update():
            ficha.value = preencher_ponto(
                figura, dominio, raio.value, fracao.value, angulo.value, modo.value, camadas_ativas(),
            )

    def atualizar_camadas(_=None):
        if ajustando:
            return
        with figura.batch_update():
            preencher_camadas(figura, raio.value, modo.value, camadas_ativas())
            atualizar_ponto()

    def atualizar_titulo():
        figura.layout.title = titulo_modo(modo.value)

    def atualizar_modo(_):
        if ajustando:
            return
        with figura.batch_update():
            atualizar_cores(raio.value*uv_unitario, superficie.z)
            atualizar_camadas()
            atualizar_titulo()

    def atualizar_raio(_=None):
        if ajustando:
            return
        r = raio.value
        with figura.batch_update(), dominio.batch_update():
            atualizar_malha()
            preencher_disco(bordo, dominio, r*circulo_unitario, r)
            atualizar_camadas()
        indicadores.value = texto_indicadores(r)

    def definir_topologia():
        nonlocal uv_unitario
        uv_unitario, faces = malha_disco(1, resolucao.value, 4*resolucao.value)
        superficie.i, superficie.j, superficie.k = faces.T.tolist()

    def mudar_resolucao(_):
        if not ajustando:
            with figura.batch_update():
                definir_topologia()
                atualizar_malha()

    def mudar_opacidade(_):
        if not ajustando:
            superficie.opacity = opacidade.value

    def restaurar(_):
        nonlocal ajustando, revisao
        ajustando = True
        for nome, controle in [
            ("raio", raio), ("resolucao", resolucao), ("opacidade", opacidade),
            ("fracao", fracao), ("angulo", angulo),
        ]:
            controle.value = CONTROLES[nome][4]
        modo.value = "uniforme"
        for chave, _, inicial in CAMADAS:
            opcoes[chave].value = inicial
        ajustando = False
        revisao += 1
        with figura.batch_update():
            figura.layout.scene.uirevision = f"camera-{revisao}"
            figura.layout.scene.camera = CAMERA
            mudar_opacidade(None)
            definir_topologia()
            atualizar_raio()
            atualizar_titulo()

    def botao_raio(rotulo, valor):
        botao = widgets.Button(
            description=rotulo, layout=widgets.Layout(width="55px"), tooltip=f"Usar raio {rotulo}",
        )
        botao.on_click(lambda _: setattr(raio, "value", valor))
        return botao

    raio.observe(atualizar_raio, names="value")
    resolucao.observe(mudar_resolucao, names="value")
    modo.observe(atualizar_modo, names="value")
    opacidade.observe(mudar_opacidade, names="value")
    for controle in (fracao, angulo):
        controle.observe(atualizar_ponto, names="value")
    for controle in opcoes.values():
        controle.observe(atualizar_camadas, names="value")
    reset = widgets.Button(description="Restaurar padrões", layout=widgets.Layout(width="155px"))
    reset.on_click(restaurar)
    presets = [botao_raio(rotulo, valor) for rotulo, valor in RAIOS_EXEMPLO]
    with figura.batch_update():
        definir_topologia()
        atualizar_raio()
        atualizar_titulo()

    def linha(controles):
        return widgets.Box(controles, layout=widgets.Layout(
            display="flex", flex_flow="row wrap", align_items="flex-start",
        ))

    coluna_figura = widgets.VBox([figura], layout=widgets.Layout(flex="2 1 490px", min_width="0"))
    coluna_ponto = widgets.VBox([dominio, ficha], layout=widgets.Layout(flex="1 1 295px", min_width="0"))
    return widgets.VBox([
        linha([raio, resolucao, modo, opacidade]),
        linha([widgets.HTML("<b>Raio de referência</b>"), *presets, reset]),
        indicadores,
        linha([widgets.HTML("<b>Ponto no disco</b>"), fracao, angulo]),
        linha(list(opcoes.values())),
        linha([coluna_figura, coluna_ponto]),
    ], layout=widgets.Layout(width="100%"))
