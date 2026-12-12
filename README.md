# Superfície de Enneper

Estudo da superfície mínima de Enneper em Python. O notebook usa SymPy para calcular as formas fundamentais e as curvaturas e Plotly para explorar a superfície em 3D. O módulo `painel_enneper.py` reúne a malha e os controles.

## Google Colab

- [Abrir no Google Colab](https://colab.research.google.com/github/phelipee15/Superficie-Enneper/blob/main/Superficie_Enneper.ipynb)

No Colab, escolha **Ambiente de execução → Executar tudo**. O painel inclui os mesmos controles do VS Code. O gráfico e o ponto no disco acompanham o arraste dos controles.

## Executar no Windows

Na pasta do projeto, com Python 3.13 instalado, rode:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\jupyter-lab.exe
```

Abra `Superficie_Enneper.ipynb` e execute todas as células. No VS Code, use **Selecionar Kernel → Ambientes do Python** e escolha `.venv\Scripts\python.exe`. Os controles também atualizam durante o arraste.