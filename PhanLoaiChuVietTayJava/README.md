# PhanLoaiChuVietTayJava

Du an phan loai chu so viet tay MNIST bang Java thuan:

- Doc dataset MNIST tu thu muc `..\data\MNIST\raw`.
- MLP tu viet bang Java, train bang backpropagation.
- Luu model ra `models\mlp-mnist.ser`.
- GUI Swing cho phep ve chu so bang chuot va bam `Du doan`.

## Build

Mo CMD tai thu muc nay:

```cmd
build.cmd
```

## Train va mo GUI

```cmd
run.cmd
```

Mac dinh lenh tren train 3 epoch roi mo GUI.

Chi train:

```cmd
run.cmd --epochs 5 --no-gui
```

Chi mo GUI voi model da train:

```cmd
run.cmd --skip-train
```

