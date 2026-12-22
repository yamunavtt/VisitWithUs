
import unittest

from streamlit.testing.v1 import AppTest


class TestVisitWithUsApp(unittest.TestCase):

    def test_prediction(self):

        app = AppTest.from_file(
            "app.py"
        ).run(timeout=30)

        self.assertEqual(len(app.exception), 0)

        app.button[0].click().run(timeout=30)

        self.assertEqual(len(app.exception), 0)

        self.assertGreater(len(app.metric), 0)


if __name__ == "__main__":
    unittest.main()
