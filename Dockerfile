FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYOPENGL_PLATFORM=osmesa

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libosmesa6 \
    libglib2.0-0 \
    libgomp1 \
    libusb-1.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml Makefile ./
COPY configs ./configs
COPY sightline ./sightline
COPY tests ./tests
COPY scripts ./scripts

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir "numpy<2.3" scipy rasterio pyproj open3d "networkx>=3" trimesh \
      PyOpenGL==3.1.7 pillow matplotlib pandas statsmodels scikit-learn pyyaml requests \
      tqdm openai pytest hypothesis freetype-py imageio six "pyglet<2" && \
    pip install --no-cache-dir --no-deps pyrender==0.1.45 && \
    pip install --no-cache-dir --no-deps -e .

CMD ["pytest", "-q", "tests/test_sar.py"]
