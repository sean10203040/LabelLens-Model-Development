import unittest

from model_dev.evaluate_product_final import metrics, target, transient


class FinalEvaluationTests(unittest.TestCase):
    def test_detector_miss_does_not_earn_credit_for_null_references(self):
        reference = target(dict.fromkeys(('product_name', 'brand', 'size', 'best_by')))
        stats = metrics([{'target': reference, 'prediction': None, 'error_category': 'upstream_no_crop'}])
        self.assertEqual(stats['all_field_accuracy'], 0)
        self.assertEqual(stats['valid_response_rate'], 0)
        self.assertEqual(stats['model_calls'], 0)

    def test_only_transient_api_failures_are_retryable(self):
        class ApiError(Exception):
            def __init__(self, code):
                self.code = code
        for code in (429, 500, 502, 503, 504):
            self.assertTrue(transient(ApiError(code)))
        for code in (400, 401, 403, 404):
            self.assertFalse(transient(ApiError(code)))
        self.assertFalse(transient(ValueError('Model quoted OCR evidence that was not supplied')))

    def test_retries_are_counted_separately_from_case_count(self):
        reference = target({'product_name': 'Milk', 'brand': None, 'size': None, 'best_by': None})
        prediction = {**reference, 'confidence': 'high'}
        stats = metrics([{'target': reference, 'prediction': prediction,
                          'attempts': [{'status': 'api_error'}, {'status': 'response'}]}])
        self.assertEqual(stats['examples'], 1)
        self.assertEqual(stats['model_calls'], 2)
        self.assertEqual(stats['additional_calls'], 1)
        self.assertEqual(stats['all_field_accuracy'], 1)
        self.assertEqual(stats['fields']['product_name']['f1'], 1)


if __name__ == '__main__':
    unittest.main()
