import unittest
import numpy as np
from PIL import Image
from model_dev.evaluate_yolo_tflite import annotations, decode, fixed_match, letterbox


class YoloEvaluationTests(unittest.TestCase):
    def test_letterbox_is_rgb_nchw_with_114_padding(self):
        tensor, geometry = letterbox(Image.new('RGB', (640, 320), (255, 0, 0)))
        self.assertEqual(geometry, (640, 320, 320, 160, 0, 80))
        self.assertEqual(tensor.shape, (1, 3, 320, 320))
        np.testing.assert_allclose(tensor[0, :, 0, 0], [114/255]*3, atol=1e-7)
        np.testing.assert_array_equal(tensor[0, :, 100, 100], [1, 0, 0])

    def test_decode_undoes_padding_and_suppresses_duplicate_boxes(self):
        raw = np.zeros((5, 2100), dtype=np.float32)
        raw[:, 0] = [.5, .5, .5, .25, .9]
        raw[:, 1] = [.5, .5, .5, .25, .8]
        predictions = decode(raw, (640, 320, 320, 160, 0, 80), .25, 20)
        self.assertEqual(len(predictions), 1)
        np.testing.assert_allclose(predictions[0]['box_xyxy'], [160, 80, 480, 240])

    def test_one_reference_cannot_match_two_predictions(self):
        predictions = [{'box_xyxy': [0, 0, 10, 10], 'score': .9}, {'box_xyxy': [0, 0, 10, 10], 'score': .8}]
        result = fixed_match(predictions, [[0, 0, 10, 10]])
        self.assertEqual((result['tp'], result['fp'], result['fn']), (1, 1, 0))
        background = fixed_match(predictions, [])
        self.assertEqual((background['tp'], background['fp'], background['fn']), (0, 2, 0))

    def test_ground_truth_preserves_normalized_box_geometry(self):
        self.assertEqual(annotations('0 0.5 0.5 0.5 0.25', 640, 320), [[160, 120, 480, 200]])
        self.assertEqual(annotations('', 640, 320), [])
        with self.assertRaises(ValueError):
            annotations('0 0.5 0.5 nan 0.2', 640, 320)


if __name__ == '__main__':
    unittest.main()
