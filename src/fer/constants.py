"""Single source of truth for values that MUST be identical in training and inference.

If you change any of these, retrain the model. The checkpoint also stores them, so
inference code reads them from the checkpoint rather than trusting these defaults.
"""

# Alphabetical order = the order torchvision's ImageFolder assigns class indices.
CLASS_NAMES = ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise")
NUM_CLASSES = len(CLASS_NAMES)

IMG_SIZE = 48          # FER-2013 images are 48x48 grayscale
NORM_MEAN = 0.5        # pixel values are scaled to [0, 1] then normalised to [-1, 1]
NORM_STD = 0.5
