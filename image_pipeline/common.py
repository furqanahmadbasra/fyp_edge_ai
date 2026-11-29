"""Constants shared by every step. Class order matches the audio branch."""
CLASS_NAMES = ["Healthy", "COPD", "Pneumonia", "Others"]
HEALTHY, COPD, PNEUMONIA, OTHERS = 0, 1, 2, 3
EMB_DIM = 256  # must equal the audio branch embedding_dim
