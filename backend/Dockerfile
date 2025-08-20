# app/Dockerfile
# ---- base (shared deps) ----
    FROM python:3.11-slim AS base
    WORKDIR /app
    
    # ---- build (has compiler; compiles your C extension) ----
    FROM base AS build
    RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential gcc  \
        gdal-bin libgdal-dev \
        proj-bin libproj-dev \
     && rm -rf /var/lib/apt/lists/*

    ENV GDAL_CONFIG=/usr/bin/gdal-config    

    # install python deps once (reused by build & runtime)
    COPY requirements.txt .
    RUN pip install --no-cache-dir -r requirements.txt \
        && pip install --no-cache-dir fastapi uvicorn[standard] aiofiles python-multipart

    # bring in your source
    COPY . .
    # builds _snic*.so next to your sources
    RUN python compile_snic_lib.py
    
    # ---- runtime (small; no compiler) ----
    ###FROM base AS runtime
    ##WORKDIR /app
    # copy only the built app from the build stage
    ##COPY --from=build /app /app
    
    # good defaults
    ##ENV PYTHONUNBUFFERED=1
    EXPOSE 8000
    # if your ASGI app is not main:app, change this accordingly
    CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
