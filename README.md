# LSGAT

Implementation of **LSGAT** for *Interpreting Temporal Knowledge Graph Reasoning (Student Abstract)*.

## Code Structure

```text
LSGAT_released
├── configs
├── data
│   ├── ICEWS18
│   └── ICEWS05-15
├── lsgat
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   ├── layers.py
│   ├── model.py
│   ├── decoder.py
│   ├── metrics.py
│   └── train.py
├── scripts
│   └── explain.py
├── requirements.txt
├── README.md
└── main.py
```

## Dependency

The validated environment uses Python 3.10, PyTorch 2.4.0, DGL 2.4.0+cu121, NumPy 2.0.1, and CUDA 12.1.

```bash
pip install -r requirements.txt
```


## Train

**ICEWS18**

```bash
nohup python -u main.py -d ICEWS18 --device cuda:0 --output runs/ICEWS18 > icews18.log 2>&1 &
```

**ICEWS05-15**

```bash
nohup python -u main.py -d ICEWS05-15 --device cuda:1 --output runs/ICEWS05-15 > icews05-15.log 2>&1 &
```

## Explain

**ICEWS18**

```bash
python scripts/explain.py --checkpoint runs/ICEWS18/best.pt --data-root data --device cuda:0 --output runs/explanations/ICEWS18
```

**ICEWS05-15**

```bash
python scripts/explain.py --checkpoint runs/ICEWS05-15/best.pt --data-root data --device cuda:1 --output runs/explanations/ICEWS05-15
```
