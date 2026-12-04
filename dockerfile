FROM python:3.11-slim

WORKDIR /workspace

# Install pinned scientific stack first for layer caching
RUN pip install --no-cache-dir \
    numpy==2.1.3 \
    scipy==1.14.1 \
    sympy==1.13.3 \
    pytest==8.3.4

COPY . /workspace

CMD ["pytest", "-q"]

