import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from processing import (
    LAP4,
    add_noise,
    conv_manual,
    gaussian_kernel,
    load_image,
    mean_kernel,
    sample_image,
    to_u8,
)


class ProcessingTests(unittest.TestCase):
    def test_mean_kernel_normalized(self):
        kernel = mean_kernel(5)
        self.assertEqual(kernel.shape, (5, 5))
        self.assertAlmostEqual(float(kernel.sum()), 1.0)

    def test_gaussian_kernel_normalized(self):
        kernel = gaussian_kernel(7, 1.5)
        self.assertEqual(kernel.shape, (7, 7))
        self.assertAlmostEqual(float(kernel.sum()), 1.0, places=6)

    def test_manual_convolution_matches_opencv(self):
        image = np.arange(25, dtype=np.uint8).reshape(5, 5)
        manual = conv_manual(image, LAP4)
        opencv = cv2.filter2D(
            image.astype(np.float32),
            cv2.CV_32F,
            LAP4,
            borderType=cv2.BORDER_REPLICATE,
        )
        np.testing.assert_allclose(manual, opencv, atol=1e-5)

    def test_to_u8_clips_values(self):
        result = to_u8(np.array([-10.0, 128.0, 300.0]))
        np.testing.assert_array_equal(result, np.array([0, 128, 255], dtype=np.uint8))

    def test_load_image_resizes_large_upload(self):
        image = np.full((1000, 1200, 3), (10, 80, 200), dtype=np.uint8)
        encoded_ok, encoded = cv2.imencode(".png", image)
        self.assertTrue(encoded_ok)
        uploaded = Mock()
        uploaded.getvalue.return_value = encoded.tobytes()

        result = load_image(uploaded)

        self.assertEqual(result.shape, (750, 900, 3))
        np.testing.assert_array_equal(result[0, 0], image[0, 0])

    def test_load_image_reports_invalid_upload_and_uses_demo(self):
        uploaded = Mock()
        uploaded.getvalue.return_value = b"not an image"

        with patch("processing.st.error") as show_error:
            result = load_image(uploaded)

        show_error.assert_called_once()
        self.assertEqual(result.shape, sample_image().shape)

    def test_noise_is_reproducible_without_mutating_input(self):
        image = np.full((20, 20, 3), 128, dtype=np.uint8)
        original = image.copy()

        first = add_noise(image, "Gaussien", 20, seed=7)
        second = add_noise(image, "Gaussien", 20, seed=7)

        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(image, original)
        self.assertFalse(np.array_equal(first, image))


if __name__ == "__main__":
    unittest.main()
