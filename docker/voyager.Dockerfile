# Voyager agent: Python 3.11 + Node 22 (mineflayer bot runs as a child process).
FROM python:3.11-slim-bookworm

ARG NODE_MAJOR=22
RUN apt-get update \
 && apt-get install -y --no-install-recommends curl ca-certificates gnupg git \
 && curl -fsSL https://deb.nodesource.com/setup_${NODE_MAJOR}.x | bash - \
 && apt-get install -y --no-install-recommends nodejs \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Node deps first (cached unless lockfiles change)
COPY voyager/env/mineflayer/mineflayer-collectblock/package.json \
     voyager/env/mineflayer/mineflayer-collectblock/package-lock.json \
     voyager/env/mineflayer/mineflayer-collectblock/
RUN cd voyager/env/mineflayer/mineflayer-collectblock && npm ci --no-audit --no-fund
COPY voyager/env/mineflayer/mineflayer-collectblock voyager/env/mineflayer/mineflayer-collectblock
RUN cd voyager/env/mineflayer/mineflayer-collectblock && npx tsc

COPY voyager/env/mineflayer/package.json voyager/env/mineflayer/package-lock.json voyager/env/mineflayer/
RUN cd voyager/env/mineflayer && npm ci --no-audit --no-fund

# Python deps
COPY requirements.txt setup.py README.md ./
RUN pip install --no-cache-dir -r requirements.txt
# Pre-install the pinned Babel the action agent loads through JSPyBridge,
# so runs don't depend on npm at runtime.
RUN python -c "from javascript import require; require('@babel/core', '7.28.5'); require('@babel/generator', '7.28.5')"

COPY . .
RUN pip install --no-cache-dir --no-deps -e .

ENV PYTHONUNBUFFERED=1
ENTRYPOINT ["python", "run_voyager.py"]
