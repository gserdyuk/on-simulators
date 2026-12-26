import os

# The matrices are small: with many threads numpy is many times slower. Must be set before numpy is imported.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
