# EFormer

## Environment

We implement our code in `Python 3.9` and `CUDA 11.7`. See [requirements.txt](./requirements.txt) for other packages. For convenience, you can install using the following commands:
```
conda create -n EFormer python=3.9

pip install https://download.pytorch.org/whl/cu117_pypi_cudnn/torch-2.0.0%2Bcu117.with.pypi.cudnn-cp39-cp39-linux_x86_64.whl

pip install -r requirements.txt
```

## Reproducibility

Forecast total power:
```bash
bash all_elc.sh
```

Forecast each appliance:
```bash
bash all_single.sh
```