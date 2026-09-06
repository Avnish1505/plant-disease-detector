import tempfile

import cv2
import numpy as np


def enhance_image(image_path):
    """Denoise and sharpen a leaf photo, writing the result to a fresh
    temporary file so concurrent requests never clobber each other's
    output (the previous version always wrote to a fixed
    "enhanced_image.jpg" in the working directory).

    Returns the path to the enhanced image. The caller owns that file and
    is responsible for deleting it once done (see preprocessing.py).
    """
    # Load image
    image = cv2.imread(image_path)

    # Resize to standard size
    image = cv2.resize(image, (256, 256))

    # Denoising
    image = cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)

    # Sharpening
    kernel = np.array([[0, -1, 0],
                       [-1, 5,-1],
                       [0, -1, 0]])
    image = cv2.filter2D(src=image, ddepth=-1, kernel=kernel)

    # Save enhanced image to a unique temporary file
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        enhanced_path = tmp.name
    cv2.imwrite(enhanced_path, image)

    return enhanced_path
