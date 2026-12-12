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

def painel_dominio():
    disco = go.Scatter(fill="toself", fillcolor="#e0f1f2", name="Disco",
                      mode="lines", line=dict(color=AZUL, width=2),
                      hoverinfo="skip", showlegend=False)
    ponto = go.Scatter(mode="markers", marker=dict(color=LARANJA, size=10),
                       name="Parâmetro selecionado", showlegend=False,
                       hovertemplate="u=%{x:.3f}, v=%{y:.3f}<extra></extra>")
    figura = go.FigureWidget([disco, ponto])
    figura.update_layout(
        title=dict(text="Disco dos parâmetros", x=0.04, font=dict(size=15)),
        width=295, height=265, margin=dict(l=43, r=12, t=30, b=34), template="plotly_white",
        font=dict(color=ESCURO), xaxis=dict(title="u", fixedrange=True, constrain="domain"),
        yaxis=dict(title="v", fixedrange=True, scaleanchor="x", scaleratio=1, constrain="domain"),
    )
    return figura

def figura_dashboard():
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
    figura = go.FigureWidget([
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


def controle_raio(continuo):
    return widgets.FloatSlider(
        value=RAIO_INICIAL, min=0.1, max=3, step=0.01, description="Raio r",
        readout_format=".3f", continuous_update=continuo, style=ESTILO_SLIDER,
        layout=widgets.Layout(width="245px"),
    )


def seletor_modo():
    return widgets.Dropdown(
        options=MODOS, description="Visualização", style={"description_width": "initial"},
        layout=widgets.Layout(width="320px"),
    )


def figura_colab(r, modo):
    """Prepara a figura exibida diretamente na saída de uma célula do Colab."""
    figura = figura_base(r, so_bordo=modo in ("bordo", "malha"))
    if modo == "malha":
        figura.data[0].visible = False
        traco = linha_3d("Malha", AZUL, 3)
        traco.x, traco.y, traco.z = linhas_parametricas(r)
        figura.add_trace(traco)
    elif modo != "bordo":
        traco = figura.data[0]
        colorir(traco, modo, np.asarray(traco.customdata).T, np.asarray(traco.z), r)

    titulo = "H = 0 em todo o disco" if modo == "H" else ROTULOS_MODO[modo]
    figura.update_layout(title_text=titulo)
    return figura


def painel_colab():
    """Exibe controles e gráfico na mesma saída HTML."""
    from json import loads

    from google.colab import output
    from IPython.display import HTML, JSON

    def atualizar(r, modo, revisao):
        r = float(r)
        if not 0.1 <= r <= 3 or modo not in ROTULOS_MODO:
            raise ValueError("Raio ou modo de visualização inválido.")
        figura = figura_colab(r, modo)
        figura.layout.scene.uirevision = f"camera-colab-{int(revisao)}"
        return JSON(loads(figura.to_json()))

    output.register_callback("enneper.figura", atualizar)

    opcoes = "".join(f'<option value="{modo}">{rotulo}</option>' for rotulo, modo in MODOS)
    controles = f"""
<div class="enneper-controles" style="display:flex; align-items:center; flex-wrap:wrap;
     gap:10px 18px; padding:10px 14px; background:#f3f7f9; color:#15354b; font:14px system-ui">
  <label>Raio r
    <input type="range" min="0.1" max="3" step="0.01" value="{RAIO_INICIAL}"
           style="accent-color:#0057b8; vertical-align:middle">
    <output>{RAIO_INICIAL:.3f}</output>
  </label>
  <label>Visualização <select>{opcoes}</select></label>
  <button type="button">Restaurar padrões</button>
  <span role="status">Carregando a figura…</span>
</div>
"""
    script = """
const grafico = document.getElementById('{plot_id}');
const controles = grafico.closest('.enneper-colab').querySelector('.enneper-controles');
const raio = controles.querySelector('input');
const leitura = controles.querySelector('output');
const modo = controles.querySelector('select');
const reset = controles.querySelector('button');
const estado = controles.querySelector('[role="status"]');
let pedido = 0;
let revisao = 0;

async function atualizar() {
    const atual = ++pedido;
    estado.textContent = 'Atualizando…';
    try {
        const resposta = await google.colab.kernel.invokeFunction(
            'enneper.figura', [raio.valueAsNumber, modo.value, revisao], {}
        );
        if (atual !== pedido) return;
        const figura = resposta.data['application/json'];
        await Plotly.react(grafico, figura.data, figura.layout, {responsive: true});
        estado.textContent = '';
    } catch (erro) {
        if (atual === pedido) {
            estado.textContent = 'Execute a célula novamente para atualizar a figura.';
        }
        console.error(erro);
    }
}

raio.addEventListener('input', () => { leitura.value = raio.valueAsNumber.toFixed(3); });
raio.addEventListener('change', atualizar);
modo.addEventListener('change', atualizar);
reset.addEventListener('click', () => {
    raio.value = raio.defaultValue;
    leitura.value = raio.valueAsNumber.toFixed(3);
    modo.selectedIndex = 0;
    revisao++;
    atualizar();
});
estado.textContent = '';
"""
    figura = figura_colab(RAIO_INICIAL, "uniforme")
    figura.layout.scene.uirevision = "camera-colab-0"
    grafico = figura.to_html(
        full_html=False, include_plotlyjs="cdn", post_script=script,
        config={"responsive": True},
    )
    return HTML(f'<div class="enneper-colab">{controles}{grafico}</div>')


def painel_enneper():
    """Cria o painel com controle de raio, modos de cor e informações do ponto."""
    if "google.colab" in sys.modules:
        return painel_colab()

    raio, modo = controle_raio(True), seletor_modo()
    resolucao = widgets.IntSlider(
        value=RESOLUCAO_INICIAL, min=8, max=42, description="Anéis", style=ESTILO_SLIDER,
        continuous_update=False, layout=widgets.Layout(width="225px"),
    )
    opacidade = widgets.FloatSlider(
        value=0.94, min=0.15, max=1, step=0.01, description="Opacidade",
        continuous_update=False, style=ESTILO_SLIDER, layout=widgets.Layout(width="225px"),
    )
    fracao = widgets.FloatSlider(
        value=0.56, min=0, max=1, step=0.01, description="ρ/r",
        continuous_update=False, style=ESTILO_SLIDER, layout=widgets.Layout(width="245px"),
    )
    angulo = widgets.IntSlider(
        value=35, min=0, max=359, description="θ (°)", continuous_update=False,
        style=ESTILO_SLIDER, layout=widgets.Layout(width="245px"),
    )
    opcoes = {
        chave: widgets.Checkbox(
            value=chave in ("bordo", "duplas"), description=rotulo, indent=False,
            layout=widgets.Layout(width="auto", margin="0 15px 0 0"),
        )
        for chave, rotulo in [
            ("bordo", "Bordo"), ("malha", "Malha"), ("tangentes", "Tangentes"),
            ("normal", "Normal"), ("plano", "Plano tangente"),
            ("secoes", "Seções principais"), ("duplas", "Autointerseções"),
        ]
    }
    figura, dominio = figura_dashboard(), painel_dominio()
    (superficie, bordo, grade, dupla_a, dupla_b, extremos, plano, secao_u, secao_v,
     seta_u, seta_v, seta_n, ponto) = figura.data
    indicadores, ficha = widgets.HTML(), widgets.HTML()
    ajustando = False
    revisao = 0
    uv_unitario = None
    circulo_unitario = circunferencia(1)

    def ativo(chave):
        return opcoes[chave].value

    def atualizar_cores(uv, z):
        colorir(superficie, modo.value, uv, z, raio.value)

    def atualizar_malha():
        uv = raio.value*uv_unitario
        xyz = enneper(*uv)
        # O FigureWidget reconcilia as listas com os valores enviados pelo navegador.
        superficie.x, superficie.y, superficie.z = xyz.tolist()
        superficie.customdata = uv.T.tolist()
        atualizar_cores(uv, xyz[2])

    def atualizar_ponto(_=None):
        if ajustando:
            return
        r = raio.value
        u, v = polar(fracao.value*r, np.deg2rad(angulo.value))
        p, a, b, n, (kg, hm, ka, kb) = dados_ponto(u, v)
        tang_u, tang_v = a/np.linalg.norm(a), b/np.linalg.norm(b)
        escala = 0.24*r*np.sqrt(1+r*r)
        mostrar_ponto = modo.value != "bordo"
        with figura.batch_update(), dominio.batch_update():
            ponto.x, ponto.y, ponto.z = p[:, None].tolist()
            dominio.data[1].x, dominio.data[1].y = [u], [v]
            if mostrar_ponto and ativo("plano"):
                cantos = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
                xyz = np.column_stack([p + 0.65*escala*(s*tang_u + t*tang_v) for s, t in cantos])
                plano.x, plano.y, plano.z = xyz.tolist()
            vetores = [
                (seta_u, tang_u, n, "tangentes"), (seta_v, tang_v, n, "tangentes"),
                (seta_n, n, tang_u, "normal"),
            ]
            for seta, versor, transversal, chave in vetores:
                if mostrar_ponto and ativo(chave):
                    ponta = p + escala*versor
                    base = ponta - 0.24*escala*versor
                    asa = 0.11*escala*transversal
                    xyz = np.column_stack([p, ponta, base + asa, ponta, base - asa])
                    seta.x, seta.y, seta.z = xyz.tolist()
            if mostrar_ponto and ativo("secoes"):
                limite = min(0.35, 0.75*escala)
                passo = np.linspace(-limite, limite, 31)
                for secao, tangente, k in [(secao_u, tang_u, ka), (secao_v, tang_v, kb)]:
                    xyz = p[:, None] + tangente[:, None]*passo + n[:, None]*(k*passo**2/2)
                    secao.x, secao.y, secao.z = xyz.tolist()

        def vetor(valores):
            return "(" + ", ".join(f"{q:.4f}" for q in valores) + ")"

        ficha.value = (
            f'<div style="border-top:1px solid {BORDA}; padding:10px 4px; color:{ESCURO}">'
            f'<b>Ponto hiperbólico</b><br>(u, v) = {vetor((u, v))}<br>'
            f'X = {vetor(p)}<br>Xᵤ = {vetor(a)}<br>Xᵥ = {vetor(b)}<br>N = {vetor(n)}<br>'
            f'K = {kg:.5g} · H = {hm:g}<br>k₁ = {ka:.5g} · k₂ = {kb:.5g}</div>'
        )

    def atualizar_camadas(_=None):
        if ajustando:
            return
        r, modo_atual = raio.value, modo.value
        isolado = modo_atual == "bordo"
        mostrar_grade = not isolado and (ativo("malha") or modo_atual == "malha")
        mostrar_extremos = not isolado and ativo("duplas") and r >= RAIO_CRITICO
        mostrar_duplas = mostrar_extremos and r > RAIO_CRITICO
        with figura.batch_update():
            superficie.visible = modo_atual not in ("bordo", "malha")
            bordo.visible = isolado or ativo("bordo")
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
            plano.visible = not isolado and ativo("plano")
            seta_u.visible = seta_v.visible = not isolado and ativo("tangentes")
            seta_n.visible = not isolado and ativo("normal")
            secao_u.visible = secao_v.visible = not isolado and ativo("secoes")
            atualizar_ponto()

    def atualizar_titulo():
        figura.layout.title = dict(
            text="H = 0 em todo o disco" if modo.value == "H" else modo.label, x=0.035,
            font=dict(size=17),
        )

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
        limite = 1.12*r
        with figura.batch_update(), dominio.batch_update():
            atualizar_malha()
            disco = r*circulo_unitario
            bordo.x, bordo.y, bordo.z = enneper(*disco).tolist()
            dominio.data[0].x, dominio.data[0].y = disco.tolist()
            dominio.layout.xaxis.range = dominio.layout.yaxis.range = [-limite, limite]
            atualizar_camadas()
        area, comprimento = area_bordo(r)
        estabilidade, intersecoes = estado_raio(r)
        indicadores.value = (
            f'<div style="padding:10px 12px; border-top:1px solid {BORDA}; '
            f'border-bottom:1px solid {BORDA}; color:{ESCURO}; line-height:1.7">'
            f'<b>r = {r:.5g}</b> &nbsp; H = 0 &nbsp; A = {area:.4f} unid.² '
            f'&nbsp; L = {comprimento:.4f} unid.<br>'
            f'<b>Estabilidade</b> {estabilidade} &nbsp; <b>Autointerseções</b> {intersecoes}</div>'
        )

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
        raio.value, resolucao.value, modo.value, opacidade.value = RAIO_INICIAL, RESOLUCAO_INICIAL, "uniforme", 0.94
        fracao.value, angulo.value = 0.56, 35
        for chave, controle in opcoes.items():
            controle.value = chave in ("bordo", "duplas")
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
