# Feature Selection Gene Dataset

Dataset: https://archive.ics.uci.edu/dataset/401/gene+expression+cancer+rna+seq

## Iniciar ambiente virtual

```
python -m venv .venv
```

```
source .venv/bin/activate
```

```
pip install -r requirements.txt
```

```
deactivate
```

# Ou via Docker

```
# docker run --gpus all -it tensorflow/tensorflow:latest-gpu -v ./notebooks:/tf/notebooks

docker run -it -p 8888:8888 -v ./notebooks:/tf/notebooks jupyter/tensorflow-notebook

docker run -it -p 8888:8888 -v ./notebooks:/home/jovyan/work jupyter/tensorflow-notebook:cuda

docker image build --tag jupyter/tensorflow-notebook:cuda .
```