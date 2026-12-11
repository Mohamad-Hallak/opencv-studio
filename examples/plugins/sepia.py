"""My custom functions for OpenCV Studio.

Every function decorated with @custom_operation appears in the menu given by
`menu`. It receives the input image (a NumPy array) and one keyword argument
per parameter, and returns the result image. Return (image, {"Label": value})
to also show values in the Result panel; raise ValueError("...") to show a
message to the user.

Parameter types: "int", "float", "bool", "choice", "text", "color" (B, G, R)
and "image" (a second image).
"""
import cv2
import numpy as np

from opencv_studio import Choice, Param, custom_operation


@custom_operation(
    title="Sepia tone",
    menu="Custom",
    icon="color-filter",
    summary="Gives the photo a warm brown tone, like an old photograph.",
    params=[Param("strength", "Strength", "float", 1.0, min=0, max=1, step=0.05,
                  help="0 keeps the original colours, 1 is full sepia.")],
)
def sepia(img, strength):
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("Sepia needs a colour (BGR) image.")
    kernel = np.array([[0.131, 0.534, 0.272],    # new B from (B, G, R)
                       [0.168, 0.686, 0.349],    # new G
                       [0.189, 0.769, 0.393]])   # new R
    toned = cv2.transform(img, kernel)
    return cv2.addWeighted(img, 1 - strength, toned, strength, 0)
