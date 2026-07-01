# Start from a base Jupyter image
FROM jupyter/tensorflow-notebook

# Install additional modules
RUN pip install --no-cache-dir pandas scikit-learn tensorflow[and-cuda]