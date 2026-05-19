# PhanLoaiChuVietTay

Du an phan loai chu so viet tay MNIST bang mang MLP va backpropagation.

Tinh nang:

- Import dataset MNIST bang PyTorch hoac Keras.
- Train MLP voi backpropagation (`loss.backward()` trong PyTorch).
- Luu model sau khi train.
- Mo GUI Tkinter de ve chu so bang chuot.
- Bam nut `Du doan` de hien popup ket qua chu so.

## Cai dat

Can Python 3.10+.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Neu may khong nhan lenh `python`, hay cai Python tu https://www.python.org/downloads/ va chon `Add python.exe to PATH`.

Trong thu muc du an nay da co file `python.cmd`, nen tren may hien tai co the mo CMD tai thu muc du an va go truc tiep `python main.py`.

## Train va mo GUI

Train bang dataset import tu PyTorch:

```powershell
python main.py --source pytorch --epochs 5
```

Train bang dataset import tu Keras:

```powershell
python main.py --source keras --epochs 5
```

Chi train va khong mo GUI:

```powershell
python main.py --source pytorch --epochs 5 --no-gui
```

Chi mo GUI voi model da train:

```powershell
python gui.py --model models\mlp_mnist.pt
```

## Cau truc

```text
.
├── main.py
├── train.py
├── gui.py
├── requirements.txt
├── README.md
└── src
    ├── __init__.py
    ├── data.py
    └── model.py
```

Model mac dinh duoc luu tai `models/mlp_mnist.pt`.
