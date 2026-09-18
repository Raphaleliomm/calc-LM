import numpy as np



class ResidentEmbedding:
    """Reuse the decoded output-head matrix; no separate embedding or I/O."""
    def __init__(self, weights):
        self.weights = weights
        self.vocab_size, self.dim = weights.shape
        self.lookups = 0
        self.bytes_read = 0
        self.file_size_bytes = 0

    def lookup(self, token_id):
        self.lookups += 1
        return self.weights[int(token_id)]

    def lookup_batch(self, ids):
        return np.stack([self.lookup(i) for i in ids])

    def close(self):
        pass
